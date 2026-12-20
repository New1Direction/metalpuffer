# How fast did the M4 learn Breakout?

**Four-minibatch MinGRU reached 700 in a median 3.99685 seconds on the development seeds.**
All 12 seeds reached 700. The final policies averaged **846.59** over 12,288 CPU reference episodes.
Six of the 12 crossed in under four seconds. The estimated 95% interval for the median spans **3.833–4.115 s**.
Those seeds informed tuning. On fresh seeds, this configuration averaged 851.47 CPU points and took a median 4.0723 seconds.

The fastest MLP in the 12-seed comparison processed 17.93 million steps per second and reached 700 in only four of 12 runs.
At two passes, seven runs reached 700. No tested MLP met the reliability or quality requirement.
The engine defaults are unchanged.

## First fresh trial, four-layer MinGRU

After selection, [seeds 501–512](specs/holdout.json) tested the original four-minibatch candidate
against untouched main. It reached 700 sooner than main on all 12 pairs. Only **one** candidate run
beat four seconds, so the earlier sub-four-second result did not hold up.

| Configuration | Median SPS | Steps to 700 | Median T700 | P90 T700 | Eval score | Seeds passed | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Main 020f617, 2 minibatches](results/fresh_main.json) | 11.45M | 49.94M | 4.352 s | 4.562 s | 819.3 | 12/12 | 1.00× |
| [Branch 4439462, 4 minibatches](results/fresh_mingru_m4.json) | 10.99M | 44.76M | 4.072 s | 4.212 s | 851.5 | 12/12 | 1.07× |

The candidate median was **4.0723 s** (95% interval 4.022–4.157). The paired difference of
medians was −0.280 s [−0.467, −0.182]. The mean time difference was −0.310 s [−0.398, −0.201],
sign-flip p = 0.00049. CPU score rose by 32.21 points [17.15, 51.40], p = 0.00244, meeting
both quality tests against a −16.39 point margin. The [full result](profiles/m4_validation/verdict.txt)
includes paired t intervals. Cold wall time to complete all 54.92M steps and save the checkpoint
was 5.058 s for the candidate versus 4.862 s for main. Both ran 12,288 evaluation episodes.

[All 12 seed pairs](profiles/pairs_501.svg) and their [plotted values](profiles/pairs_501.csv)
are available. The evaluator retained all capped episodes, including 28 for main and 21 for the
candidate, with the score at the standard 36,000-step cap.

This and the later experiments used a [10-core M4 GPU](profiles/m4_validation/machine_gpu.txt),
16 GB of unified memory and macOS 26.5.1 with Low Power Mode off. The
[before](profiles/m4_validation/machine_before.txt) and [after](profiles/m4_validation/machine_after.txt)
readings showed 247 MB of allocated swap with unchanged swap-in and swap-out counts, normal memory
pressure and no thermal warning. The [v2 speed study](../v2/PLAN.md) treats swap-allocated
measurements as exploratory. These results describe the running Mac and do not claim a fresh-boot
measurement.

## Original development comparison

Scores are means over all evaluated final policies. Speedup divides the contemporaneous two-minibatch
baseline median by the row's median. A dash in the timing columns means the full cohort did not reach
the threshold or the original measurement was unavailable. Partial cohorts appear separately below.

| Configuration | Median SPS | Steps to 700 | Median T700 | P90 T700 | Eval score | Seeds passed | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original historical baseline | 11.45M | — | 4.420 s | — | 806.1 | 12/12 | — |
| [Baseline rerun, MinGRU, 2 minibatches](results/orig_mingru.json) | 11.75M | 49.74M | 4.223 s | 4.410 s | 818.3 | 12/12 | 1.00× |
| [Main + compatibility fix, MLP depth 1](results/main_d1.json) | 11.66M | — | — | — | 229.7 | 0/12 | — |
| [Main + compatibility fix, MLP depth 2](results/main_d2.json) | 8.03M | — | — | — | 287.2 | 0/12 | — |
| [Main + compatibility fix, MLP depth 4](results/main_d4.json) | 5.53M | — | — | — | 137.8 | 0/12 | — |
| [Best tested MLP depth 1, 4 minibatches](results/c12_mlp_d1_E1M4.json) | 17.93M | — | — | — | 662.3 | 4/12 | — |
| [Best tested MLP depth 2, 4 minibatches](results/c12_mlp_d2_E1M4.json) | 13.76M | — | — | — | 639.4 | 7/12 | — |
| [Best tested MLP depth 4, 4 minibatches](results/c12_mlp_d4_E1M4.json) | 9.93M | — | — | — | 649.6 | 6/12 | — |
| [Optimized MinGRU, 2 minibatches](results/c12_mingru_base.json) | **12.39M** | 49.41M | 4.052 s | **4.173 s** | 820.5 | 12/12 | 1.04× |
| [Optimized MinGRU, Muon 0.08 and 0.92](results/c12_mingru_mlr080_mom92.json) | 12.35M | 49.55M | 4.009 s | 4.339 s | 810.9 | 12/12 | 1.05× |
| **[Development winner, MinGRU, 4 minibatches](results/c12_mingru_M4.json)** | 11.40M | **44.50M** | **3.997 s** | 4.392 s | **846.6** | **12/12** | **1.06×** |

The first row comes from the prior benchmark brief, which also reported a peak of 11.60M SPS. At main commit `020f617`, the preset enabled
MinGRU-only kernels for an MLP and failed the shape check. The original export also lacked the
loop biases and gates. The first runnable comparison used `16bbf4b`, which dispatches the preset by
architecture and exports looped policies as MPW v6. The rows named `main_d*` in raw data use that
commit. The holdout uses untouched main for MinGRU. No result for a patched binary is attributed
to the unmodified one.

### What the misses cost

These times describe **only the runs that crossed 700**. They cannot be used to rank the MLP against
an arm with 12 successes. All misses, including the depth-4 seed 307 stall, remain in the raw files.

| Optimized MLP | Crossings | Misses | Median steps on hits | Mean T700 on hits | Median | P90 | Best |
|---|---:|---:|---:|---:|---:|---:|---:|
| Depth 1 | 4 | 8 | 49.81M | 2.824 s | 2.813 s | 2.942 s | 2.707 s |
| Depth 2 | 7 | 5 | 51.64M | 3.783 s | 3.853 s | 3.888 s | 3.454 s |
| Depth 4 | 6 | 6 | 50.99M | 5.090 s | 5.086 s | 5.385 s | 4.715 s |

## Uncertainty in the original development comparison

Seeds 301–303 screened configurations. The larger comparison reused them within 301–312.
The original run order used a reproducible independent shuffle per seed. The new holdout balances
the order exactly, six first positions per build. The baseline rerun preceded optimization, so even
paired seeds across those stages cannot control for changes in machine load. The two optimized
MinGRU configurations were interleaved within the same stage.

Differences are the four-minibatch candidate minus the named control. Training seeds are the
independent units. Mean differences use the [repository's paired procedure](../v2/paired.py)
with 20,000 BCa bootstrap resamples and a two-sided exact sign-flip test. The median comparison
resamples the same 12 seed indices for both arms and takes the difference of their medians.
All intervals are 95%. These development intervals do not adjust for configuration selection.

| Control | Mean T700 difference [CI], s | Median T700 difference [CI], s | Mean eval difference [CI] | Eval sign-flip p | 2% margin |
|---|---:|---:|---:|---:|---:|
| Baseline rerun | −0.1845 [−0.354, +0.034] | −0.226 [−0.481, +0.024] | +28.29 [+13.75, +45.66] | 0.0054 | −16.37 |
| Optimized, 2 minibatches | −0.0002 [−0.083, +0.120] | −0.055 [−0.178, +0.057] | +26.07 [+7.98, +42.82] | 0.0210 | −16.41 |

Both comparisons meet the repository learning check and the prespecified 2% non-inferiority
criterion on development data. Both timing intervals include zero. Four minibatches reduced the
median steps to threshold by 9.95% versus the optimized two-minibatch run. Median throughput fell
by 7.96%, and the slowest crossing took 4.584 s. Mean times were nearly identical.
None of these original configurations achieved both a 3.50 s median and 13M sustained SPS at 12/12 success.

## Timing and resources

The 237 original development logs contain 101,232 iterations across 49 configurations. Of these runs,
195 had final checkpoints scored over 1,024 reference episodes each (199,680 episodes total).
The 42 Stage 4A screening runs used training metrics only. No recorded run reported sleep
or a thermal warning. The host identified itself as an Apple M4 with four performance cores, six
efficiency cores and 16 GB of unified memory. A later hardware check confirmed 10 GPU cores.

T700 uses the first logged `ep_return >= 700` and that iteration's `elapsed_s`, including iteration 1.
Each main comparison ran all 419 iterations of 4,096 environments × 32 steps (54,919,168 steps).
Cold wall time covers process launch through final checkpoint save. The driver warms shader compilation
before the timed launches. Cold wall time can therefore include cached pipelines. Evaluation is separate.
Warm throughput removes iteration 1. Peak is the highest **cumulative** engine SPS observed after
the initial 10% of a run. Timings below are medians except where labeled.

| Configuration | Warm SPS | Peak SPS | Iteration 1 | Mean T700 | Best T700 | Warm T700 | Full training | Cold wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline rerun | 11.75M | 12.36M | 11.90 ms | 4.228 s | 3.987 s | 4.211 s | 4.675 s | 4.7405 s |
| Main + fix D1 | 11.67M | 11.88M | 11.70 ms | — | — | — | 4.709 s | 4.766 s |
| Main + fix D2 | 8.03M | 8.16M | 16.70 ms | — | — | — | 6.836 s | 6.889 s |
| Main + fix D4 | 5.53M | 5.64M | 24.30 ms | — | — | — | 9.939 s | 9.993 s |
| Optimized D1 | 17.93M | 18.52M | 8.10 ms | — | 2.707 s | — | 3.064 s | 3.118 s |
| Optimized D2 | 13.76M | 14.16M | 10.55 ms | — | 3.454 s | — | 3.991 s | 4.048 s |
| Optimized D4 | 9.93M | 10.16M | 14.10 ms | — | 4.715 s | — | 5.529 s | 5.586 s |
| Optimized MinGRU, 2 | 12.39M | 12.92M | 11.85 ms | 4.043 s | 3.784 s | 4.040 s | 4.434 s | 4.495 s |
| Optimized MinGRU, 4 | 11.40M | 11.77M | 13.35 ms | 4.043 s | 3.795 s | 3.984 s | 4.818 s | 4.875 s |

The stage columns summarize the engine's smoothed GPU timing estimates after iteration 1.
The engine folds recomputed GAE into the learner on these runs, so separate GAE time reads zero.
Sync is the residual wall time. CPU seconds sum process user and system time across threads.
The logs lack isolated CPU command submission time. RSS and footprint are medians of per-run peaks.

| Configuration | Rollout ms | Learner ms | Sync ms | CPU s | RSS MiB | Footprint MiB |
|---|---:|---:|---:|---:|---:|---:|
| Baseline rerun | 3.68 | 7.47 | 0.025 | 25.12 | 172.4 | 336.7 |
| Main + fix D1 | 2.18 | 9.05 | 0.025 | 0.08 | 46.7 | 246.2 |
| Main + fix D2 | 2.63 | 13.64 | 0.024 | 0.08 | 46.7 | 262.2 |
| Main + fix D4 | 3.57 | 20.11 | 0.032 | 0.085 | 46.8 | 294.3 |
| Optimized D1 | 1.75 | 5.54 | 0.016 | 8.165 | 138.4 | 233.9 |
| Optimized D2 | 2.20 | 7.33 | 0.018 | 12.82 | 146.2 | 249.7 |
| Optimized D4 | 3.07 | 10.09 | 0.018 | 19.76 | 153.0 | 272.5 |
| Optimized MinGRU, 2 | 3.00 | 7.56 | 0.026 | 24.17 | 175.6 | 359.7 |
| Optimized MinGRU, 4 | 2.94 | 8.51 | 0.026 | 23.845 | 176.2 | 296.1 |

## What limited the M4?

### Looped MLP

The [MLP profiles used below](profiles/) each sample 29 of 32 iterations after three warmup iterations.
These passes used one physical block, width 64, two minibatches and the 118-observation Breakout
plugin. Values are milliseconds per iteration. The two backward columns use the engine's original
encoder labels. The fused FlashPPO time includes both directions and the loss.

| Depth | Input forward | Head forward | `bwd_heads` | `bwd_enc` | Muon before → after SIMD | Fused FlashPPO | GPU command buffers before → after |
|---|---:|---:|---:|---:|---:|---:|---:|
| [1](profiles/main_d1.txt) | 1.417 | 0.557 | 2.140 | 1.056 | 2.841 → 0.402 | [3.975](profiles/opt2_flash_final_d1.txt) | 11.501 → 7.785 |
| [2](profiles/main_d2.txt) | 2.775 | 0.556 | 5.381 | 1.054 | 2.840 → 0.404 | [5.820](profiles/opt2_flash_final_d2.txt) | 16.502 → 10.359 |
| [4](profiles/main_d4.txt) | 4.697 | 0.557 | 9.746 | 1.058 | 2.844 → 0.403 | [8.617](profiles/opt2_flash_final_d4.txt) | 23.821 → 14.388 |

Muon was a fixed cost across depths. The [SIMD-group optimizer](../../shaders/opt.metal)
cut that cost by about 86% in isolation. The largest cost at depth four was the backward pass.
The [FlashPPO kernel](../../shaders/ppo.metal) specializes the loop count, processes 32 samples
per tile and uses 256 threads for this shape. It fuses bias, activation, gate and residual updates.
The 64 × 64 half-precision weight matrix occupies 8 KiB of threadgroup memory. The kernel stores
the activations and preactivations in a per-slice half-precision device buffer. This lets the backward
pass revisit each residual step once and accumulate the shared weight gradients in FP32. It also
means intermediate state still moves through device memory.

For the 120 padded input columns, the variant that stages the weight matrix in threadgroup memory
took [3.948](profiles/opt2_flash_1tg_d1.txt), [5.804](profiles/opt2_flash_1tg_d2.txt) and
[8.625](profiles/opt2_flash_1tg_d4.txt) ms at depths 1, 2 and 4. The streaming variant took
[4.220](profiles/opt2_flash_2tg_d1.txt), [6.371](profiles/opt2_flash_2tg_d2.txt) and
[9.619](profiles/opt2_flash_2tg_d4.txt) ms. These short measurements favor staging. They do
not directly measure achieved SIMD occupancy, register spills or cache residency. The archived
`flash_only_d*` profiles use the built-in 37-observation environment and are excluded here.

The final 36 MLP logs report FlashPPO CPU sharing and the requested depth. The
[rollout tuner](profiles/rollout_choice.csv) picked the JIT megakernel for 35 of those runs
and the single encoder for all 36 MinGRU runs. The old logs lack the exact specialized pipeline
name. The updated profiler records the first FlashPPO dispatch, loop depth, SIMD width, static
threadgroup memory and thread limit. A new check rejects generic fallback at each MLP depth.

### MinGRU

The most reliable learner spends most of its time updating the policy. In a
[47-iteration GPU sample](profiles/mingru_minibatches.txt), four minibatches raised command
buffer time from 10.757 to 11.918 ms. The fused backward pass alone accounted for 0.587 ms of
the increase. The rollout body took 2.316 ms with either setting.

| Minibatches | Forward ms | Fused backward ms | Heads and loss ms | Muon ms | Profiling encoders per iteration |
|---|---:|---:|---:|---:|---:|
| 2 | 2.530 | 3.859 | 0.473 | 0.131 | 83 |
| 4 | 2.701 | 4.446 | 0.639 | 0.262 | 101 |

With four minibatches, turning off [CPU sharing](profiles/mingru_sharing.txt) reduced throughput
from 11.10M to 8.29M SPS on one seed. A separate [six-to-nine worker sweep](profiles/mingru_workers.txt)
ranged from 11.56M to 11.81M SPS. The [work split](profiles/mingru_split.txt) varied by job type.
One seed cannot establish a better worker count. The automatic setting stays in place.

`MP_PROFILE_KERNELS=1` splits encoders and disables some fast paths, including the JIT rollout,
zero-copy boundary and inline GAE. These times help locate costs. They cannot be added to the
unprofiled wall times above. The updated host timer measures encoding through submission or
handoff to the CPU worker. It excludes the wait for the preceding iteration and any later worker
commit. CPU and GPU intervals overlap.

## What the search ruled out

The [specifications](specs/) and [per-seed CSV and JSON files](results/) preserve the staged
search. Seven earlier [single-seed probes](profiles/preflight.csv) have no matching full run
records or CPU evaluations. They are separate from the 237 scheduled runs.

- The [four-block, width-32 screen](specs/phase1_matched_L4H32_screen.json) reached 700 on
  0/3 seeds at each depth. Its mean evaluation scores were 101.2, 97.0 and 129.4.
- The [24.27M SPS MLP](results/s4b_d1_M4_rgae.json) reached 700 on 1/3 seeds and scored 452.7.
  The [49.8M-step MinGRU schedule](results/s4c_mingru_S49.8M.json) reached 700 on 2/3 seeds.
- [Increasing the Muon learning rate to 0.08 and momentum to 0.92](results/s4d_mingru_mlr080_mom92.json)
  gave a 3.874 s median on three seeds. The [12-seed result](results/c12_mingru_mlr080_mom92.json)
  was 4.009 s. The four-minibatch run retained the original Muon settings.

The original screens covered widths 32, 64 and 128, one, two and four blocks, depths 1, 2 and 4,
2,048 and 4,096 environments, horizons 16 and 32, one to three epochs, two to eight minibatches,
GAE recomputation, learning rates, momentum and cosine budgets of 39.85M–70.25M steps.

## Why fewer recurrent layers helped

The four-layer profile pointed to the cost of the learner. The [layer screen](specs/stage5a_layers.json)
kept the 54,919,168-step budget, 4,096 environments, 32-step horizon, 32 hidden units and one
epoch. All candidates started from scratch. With four minibatches, reducing the number of layers
from four to two raised median throughput by 52% while steps to 700 stayed close to 46M. The
one-layer policies required more frequent updates to learn reliably.

| Three-seed screen | Median SPS | Median steps to 700 | Median T700 | Mean CPU score | Crossings |
|---|---:|---:|---:|---:|---:|
| [4 layers, 4 minibatches](results/s5a_gru_L4M4.json) | 11.36M | 46.01M | 4.048 s | 845.2 | 3/3 |
| [3 layers, 4 minibatches](results/s5a_gru_L3M4.json) | 13.74M | 46.14M | 3.374 s | 847.3 | 3/3 |
| [2 layers, 4 minibatches](results/s5a_gru_L2M4.json) | 17.23M | 46.01M | 2.666 s | 828.5 | 3/3 |
| [1 layer, 4 minibatches](results/s5a_gru_L1M4.json) | 23.02M | — | — | 753.7 | 2/3 |
| [1 layer, 8 minibatches](results/s5b_L1M8.json) | 17.35M | 47.32M | 2.716 s | 828.4 | 3/3 |
| [1 layer, 4 minibatches, 2,048 environments](results/s5b_L1M4_B2048.json) | 18.84M | 42.60M | 2.373 s | 852.8 | 3/3 |

In the [second screen](specs/stage5b_ppo.json), halving the environment count doubled the
number of rollouts and optimizer updates for the same step budget. The policy could use new
experience after 65,536 steps, and each update used 16,384 samples. Eight minibatches at the
original environment count also gave 16,384 samples per update, with half as many rollouts.
Only three seeds informed each of these comparisons.

The same screen varied the entropy coefficient, GAE lambda, PPO clipping, cosine schedule
length and linear decay. A two-layer AdamW run at a learning rate of 0.005 failed to reach 700
on any seed and stalled on two. All [three outcomes](results/s5b_L2M4_adamw.json) are included.
The development runs retain their full settings, so each finding applies to the combination tested.

### Additional checks on the looped MLP

The [gate and width screen](specs/stage5c_gates.json) tested one physical block and four
minibatches unless marked. With two passes at width 64, the original gate was 1/√2. Each
alternate value changed only the initialization in a temporary copy of `src/network.mm`.
These rows carry `dirty=true`, the gate value, the modified source hash and the binary hash.
The checkout and final candidate use the original initialization. The width-32 and width-96
shapes used the general path because the optimized kernel requires width 64 for this input.

| Width | Passes | Gate setting | Median SPS | Mean CPU score | Crossings |
|---|---:|---|---:|---:|---:|
| [32](results/s5c_mlp_H32_R2.json) | 2 | Default | 11.77M | 417.5 | 0/3 |
| [96](results/s5c_mlp_H96_R1.json) | 1 | None | 6.69M | 673.2 | 2/3 |
| [96](results/s5c_mlp_H96_R2.json) | 2 | Default | 4.22M | 738.1 | 1/3 |
| [64](results/s5c_mlp_H64_R2.json) | 2 | Default | 13.94M | 663.4 | 0/3 |
| [64](results/s5c_mlp_H64_R2_zero.json) | 2 | 0 | 13.94M | 615.9 | 1/3 |
| [64](results/s5c_mlp_H64_R2_quarter.json) | 2 | 0.25 | 13.92M | 598.7 | 1/3 |
| [64](results/s5c_mlp_H64_R2_unit.json) | 2 | 1 | 13.91M | 397.5 | 0/3 |
| [64](results/s5c_mlp_H64_R2_M8.json) | 2 | Default, 8 minibatches | 11.09M | 754.5 | 2/3 |

Automatic CPU sharing adapts to timing. Repeating the same training seed can produce different
weights. For example, the default width-64 two-pass MLP crossed 700 on 2/3 seeds in
[Stage 4B](results/s4b_d2_M4.json) and 0/3 here. Changing the initial gate provided no evidence
of a reliable solution.

## Correctness and regression checks

The [original 51824f3 test log](profiles/prior_correctness.txt) records the earlier gradient,
algorithm and default checkpoint identity checks. That run used a larger minibatch in place of
a failing small Breakout case. At 128 samples and depth 4 the reported GPU comparison had a
maximum absolute error of about 0.00338 against a 0.003 tolerance.

The [host regression](test_cpu.mm) reproduced the discrepancy against a scalar reference.
The CPU path carried normalized observations in FP32 while the Metal gather rounded them to
FP16. Commit `d818285` aligns the CPU representation for looped blocks with observation
normalization. The small case now has a maximum absolute error of **0.000631**, down from
0.00322 with the same tolerance. The training comparisons above have observation normalization
off. Both small and large GPU fixtures remain in [the test suite](../../src/tests.mm).

[Host checks](profiles/cpu_parity.txt) cover depths 1, 2 and 4, shared-weight and gate gradients,
loss metrics, MPW v5 and v6 export, scalar inference and batched inference. The largest export
error was 8.98 × 10⁻⁷. The reference evaluator reported zero mismatches across 16,128 logits.
The original development checkpoints were pruned, so the earlier evaluation scores can only
be checked against their saved summaries. The fresh trial retains checkpoints and MPW files.

[On-device gradient tests](profiles/m4_validation/grad.txt) passed all 28 checks and the
additional FlashPPO and rollout cases. At depth 4 and N=128 the all-CPU comparison against the
GPU reference had a maximum absolute error of 0.000787. The split CPU/GPU case reached 0.000942.
Both are below the original 0.003 limit. All [32 algorithm checks](profiles/m4_validation/algo.txt),
[environment and physics checks](profiles/m4_validation/env.txt) and the
[byte-for-byte default checkpoint check](profiles/m4_validation/identity.txt) passed. Metal
access resolved the earlier Admiral device error. The [Admiral](profiles/m4_validation/admiral_metal.txt),
[Squared](profiles/m4_validation/squared.txt), [trainer](profiles/m4_validation/trainer_python.txt)
and [evaluator](profiles/m4_validation/eval_metal.txt) GPU tests passed.

### Actual dispatch and regression checks

The on-device profiler identified `flash_ppo_train_h64_k128_1tg_f16` at each MLP depth.
All three used 120 padded inputs, 256 threads per threadgroup, SIMD width 32 and 20,992 bytes
of static threadgroup memory. These 29-sample measurements used the new build, including
automatic CPU sharing. Host time overlaps GPU time.

| Profile | Host encode and submit | GPU command buffers | FlashPPO or MinGRU backward |
|---|---:|---:|---:|
| [MLP depth 1](profiles/m4_validation/main_d1.txt) | 0.203 ms | 7.268 ms | 3.333 ms |
| [MLP depth 2](profiles/m4_validation/main_d2.txt) | 0.244 ms | 8.198 ms | 4.240 ms |
| [MLP depth 4](profiles/m4_validation/main_d4.txt) | 0.213 ms | 11.423 ms | 6.238 ms |
| [MinGRU, 2 minibatches](profiles/m4_validation/c12_mingru_base.txt) | 0.448 ms | 10.600 ms | 3.849 ms |
| [MinGRU, 4 minibatches](profiles/m4_validation/c12_mingru_M4.txt) | 0.559 ms | 11.630 ms | 4.358 ms |

The three [reference workloads](../RESULTS.md) each ran three interleaved repetitions per build
using the [repository harness](../bench.sh). All [18 trials](profiles/m4_validation/abc.csv)
finished on the first attempt without NaNs. Other GPU clients used 1.6–2.7% during these runs.
Each median increased, although three observations provide limited precision. Workload B counts
both players and trains on half the steps. Workload C uses built-in Breakout with 37 observations
and differs from the time-to-700 task. See the [full table](profiles/m4_validation/abc.md).

| Workload | Main SPS | Branch SPS | Change |
|---|---:|---:|---:|
| A · Squared | 66.95M | 69.10M | +3.2% |
| B · Duel Arena | 71.84M | 72.24M | +0.6% |
| C · Built-in Breakout | 50.23M | 51.62M | +2.8% |

## Reproduction

Run from the repository root on the M4. Start with no `MP_*` environment overrides. The driver
builds each pinned revision with its own shaders, warms compilation, runs the timed training jobs
serially, then scores the final checkpoints on the CPU. The original development comparison used
`51824f3`. To reproduce the four-minibatch configuration for one seed using the current checkout,
run the following commands.

```bash
out=$(mktemp -d)
make -j4 metalpuffer
./metalpuffer --compile-shaders
caffeinate -ims /usr/bin/time -l ./metalpuffer \
  --env-metal examples/puffer_breakout.metal --num-envs 4096 --bptt 32 \
  --minibatches 4 --epochs 1 --total-steps 54919168 \
  --gamma 0.96761483 --gae-lambda 0.982877254 --clip-coef 0.81228894 \
  --vf-coef 3.46657705 --ent-coef 0.00489364704 --max-grad-norm 1.10759413 \
  --clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute \
  --opt muon --muon-lr 0.0627130643 --muon-momentum 0.869982362 \
  --lr-schedule cosine --no-adv-norm --lr 0.1 \
  --arch mingru --hidden 32 --layers 4 --m4-maxout \
  --seed 301 --no-tui --log "$out/train.jsonl" --save "$out/ck"
./metalpuffer --convert "$out/ck" "$out/ck.mpw"
make -C bench/cross-platform eval
bench/cross-platform/build/breakout_eval --policy "mpw:$out/ck.mpw" \
  --envs 1024 --episodes-per-env 1 --seed 900002 --max-steps 36000
```

For a full replay of the six 12-seed development configurations at the original revision,
choose a new output directory. Replace the spec with any earlier stage to replay its schedule.

```bash
replay=$(mktemp -d)
python3 bench/looped_m4/run_bench.py run \
  --spec bench/looped_m4/specs/stage4f_confirm12.json --output "$replay"
```

The following checks use the committed records and the local CPU. Add `--logs` to the verifier
on the original machine to recompute training summaries from the ignored per-iteration JSONL files.
The old progress logs under `logs/` may report a median over successful crossings alone.

```bash
python3 bench/looped_m4/verify_t700.py
python3 bench/looped_m4/run_bench.py summary
python3 bench/looped_m4/run_bench.py compare --base orig_mingru --option c12_mingru_M4
python3 bench/looped_m4/run_bench.py compare --base orig_mingru --option c12_mingru_M4 --metric train_700_s
python3 bench/looped_m4/test_bench.py
bash bench/looped_m4/test_cpu.sh
```

### Fresh validation on the M4

The [holdout](specs/holdout.json) fixes training seeds **501–512**, untouched main `020f617`,
the candidate `4439462`, and 1,024 CPU episodes per final checkpoint with evaluator seed
900002 and a 36,000-step cap. That gives 12,288 episodes per build. Only the minibatch count
differs between the two training commands. Inspect the order without starting training, then run
the validation script on a Metal-enabled machine.

```bash
python3 bench/looped_m4/run_bench.py run --spec bench/looped_m4/specs/holdout.json --dry-run
bash bench/looped_m4/validate_m4.sh
```

The script runs GPU correctness checks, five diagnostic profiles, three interleaved repetitions
of workloads A, B and C for each build with one attempt per run, then the paired trial. It keeps
raw logs and checkpoints in `runs/` and refuses to overwrite existing trials. The A/B/C table
is written to `runs/validation/abc.md`. Inspect that table separately for regressions.

`python3 bench/looped_m4/verify_t700.py --holdout --logs` checks the two new result files against
the logs, seeds, order, build revisions, workload and evaluation protocol. The target requires
12/12 valid crossings per build, candidate median below 4.00 s, a pass from `learning_kept` and a
lower 95% confidence bound for the mean evaluation difference of at least −2% of the control mean.
The printed intervals quantify uncertainty even if the point estimate clears the threshold.
