# Metalpuffer training benchmarks on the Apple M4

## Release defaults

| Workload | Previous steps/s | Current steps/s | Learner samples/s | Runs per version |
|---|---:|---:|---:|---:|
| A · Squared | 32.96M | **63.71M** | 63.71M | 3 |
| B · Duel Arena self-play | 38.02M | **66.80M** | 33.40M | 48 |
| C · Mini Breakout (built-in) | 27.34M | **49.06M** | 49.06M | 3 |

These are medians against [the previous version](https://github.com/New1Direction/metalpuffer/commit/cb1ab54ebbcdaca7097742d92f1cc468cf8b2299).
Duel Arena counts steps by both players. The learner trains on half of them.

Self-play uses CPU gradients in the same iteration by default (**FL**). In [48 paired runs](logs/h2h-b48/README.md)
the new agents scored 49.67% against the previous version (95% confidence interval 46.2%–53.2%).
With `MP_CPU_LAG=1` (**F**), the median rose to 76.39M steps/s and the score fell to 46.93%
(43.5%–50.4%). The primary test was inconclusive (p = 0.079). The release favors same-iteration
updates for self-play given the risk of weaker agents at a fixed step count. Squared and Breakout
retain the faster deferred mode. Across 12 seeds, Squared returned 0.924–0.926 and Breakout's mean
return increased 3.0% (paired p = 0.013).

The development notes below call the last experimental build **final** (1132756). For B, that means
`MP_CPU_LAG=1` on this release. The other short hashes identify intermediate experiments in the local
benchmark history. The [study guide](logs/h2h-b48/README.md) maps each experiment to its runtime options.
The paired analysis at the end supersedes the initial unpaired tests.

These are throughput figures on our own small games, and Squared and Duel Arena ran slower in
[a later 48-pair check](flash_regression/README.md): 58.6M and 63.4M. See [throughput](THROUGHPUT.md)
for both sets and the benchmark rules they don't meet.

## Test machine

Machine: Mac mini, Apple M4 (4P+6E CPU, 10-core GPU), 16 GB, macOS 26.5.1. Low Power Mode off
(`pmset -g` shows `lowpowermode 0`). Every run goes through `caffeinate -i -s`.

Shaders: every number here uses the **runtime MSL** path (startup line `Shaders: runtime MSL`). This machine
has only the Command Line Tools, which ship no offline `metal` compiler, so `make` cannot build
`default.metallib`. The network kernels compile with fast math; the env kernels with safe math.

## Configs (exact commands)

```bash
# A: single agent, every counted step trained
./metalpuffer --env squared --arch mlp --layers 1 --hidden 64 --num-envs 16384 --bptt 16 --epochs 1 --minibatches 1 --total-steps 400000000 --no-tui --log A.jsonl
# B uses same-iteration updates (FL). Prefix the command with MP_CPU_LAG=1 for F.
./metalpuffer --env-metal examples/gpu_duel_arena.metal --self-play --arch mlp --layers 1 --hidden 64 --num-envs 8192 --bptt 16 --epochs 1 --minibatches 2 --total-steps 300000000 --no-tui --log B.jsonl
# C: check
./metalpuffer --env breakout --arch mlp --layers 1 --hidden 64 --num-envs 8192 --bptt 32 --epochs 1 --minibatches 2 --total-steps 240000000 --no-tui --log C.jsonl
```

To compare the two self-play modes with the same binary, run the benchmark from the repository root.

```bash
bench/bench.sh -n 3 -c B -o /tmp/metalpuffer-bench "same=$PWD;MP_CPU_LAG=0" "deferred=$PWD;MP_CPU_LAG=1"
python3 bench/summarize.py /tmp/metalpuffer-bench
```

## How the numbers are taken

`bench/bench.sh` runs each build from its own frozen copy (binary + `shaders/` + `examples/`), interleaved
repeat -> config -> build, so drift hits every build alike. `bench/summarize.py` reports the median of the
`Total SPS` that the trainer prints (the formula is unchanged: counted steps / wall time from the first
iteration). Learning metrics come from the same runs, at the full batch size.

**Other GPU users.** This Mac runs other apps and agents. WindowServer bursts reached 30-60% of GPU time
during the first attempts with other desktop apps running, which cut A from 32.4M to 28.7M. The
harness therefore reads every process's accumulated GPU time from the IORegistry (`bench/gpu_foreign.py`, no
sudo), waits until other processes use at most 9% of the GPU over a 2 s sample before a run, and repeats a run
when they took more than 20% during it. A steady ~4% from one browser (ego lite) remains in every run below;
while our run saturates the GPU that client's share reads 2-3x its idle value (the "other GPU % during"
column), so the column flags bursts, not a cost of that size.
Until the commit that added `bench/test_gpu_foreign.py`, the monitor credited each client's GPU time to
the client listed before it in the registry. Totals, and so the keep-or-repeat decisions, were unaffected;
the names quoted in this file (WindowServer, ego lite) were checked against the registry order and were
those apps' own time.

## Phase 0 summary (baseline build, cb1ab54)

| step | measured | result |
|---|---|---|
| 0a | A, B and C as specified, 3 runs each | A 31.86M, B 37.93M (trained 18.97M), C 27.07M; run-to-run spread 0.3-0.6% |
| 0b | GPU clock and power during A and B (powermetrics) | top clock (1578 MHz) for whole runs at 10-15 W: no throttling |
| 0c | FlashPPO slice count, 10 to 320 | the default 40 is within 3.5% of the best count on every config; 10 slices lose 25-31% |
| 0d | B's batch shape, 8192-32768 envs x 16-32 steps | up to +19.5% SPS, but Elo at 300M steps falls from 2052 to 1311-1564 |
| 0e | A's env count, 4096-32768; FlashPPO off | flat from 16384 envs (+0.1% at 32768); FlashPPO off -22.8% |
| 0f | A with 0-10 CPU cores kept busy | within +-3% of idle with no trend as cores are added: the trainer is not CPU-bound |
| 0g | trained SPS; per-kernel GPU time | FlashPPO is 78% of A's GPU time and 59% of B's; the rollout policy 18% of A's and 34% of B's (learner + opponent) |

## Phase 0a: baseline (commit cb1ab54), 3 runs each

Gates on the baseline: `make` builds with zero compiler and shader warnings; `--test-grad` passes
(26/26 gradchecks + SGM + SRAM rollout + FlashPPO parity + entity invariance); `--test-env` passes.

| config | median SPS | runs | trained SPS | learning (every run) | sync_ms |
|---|---|---|---|---|---|
| A | **31.86M** | 31.86 31.77 31.93 | 31.86M | return 0.924 | 0.012 |
| B | **37.93M** | 37.91 37.93 38.10 | 18.97M | Elo 2052, ko_rate 1.000, win_rate 0.505-0.507 | 0.287 |
| C | **27.07M** | 27.11 26.81 27.07 | 27.07M | return 20.113 | 0.015 |

Run-to-run spread is about 0.3% on A and 0.6% on B and C, so the 2% keep/revert bar is well above noise. A, B
and C learn deterministically from the fixed seed (identical return and Elo in every run); B's final-window
return and win_rate move by a few thousandths between runs. The README's figures (32.76M, 37.80M, 27.53M) were
taken on an earlier macOS; A and C run 2-3% below them here.

Logs: `bench/logs/phase0-baseline/` (`*.jsonl.gz` = the `--log` output, `*.out` = stdout).

### Where the GPU time goes (MP_PROFILE_KERNELS=1, see Phase 0g)

| kernel | A ms/iter | share | B ms/iter | share |
|---|---|---|---|---|
| flash_ppo (FlashPPO train) | 6.435 | 77.7% | 1.878 | 58.8% |
| rollout_net (learner policy) | 1.528 | 18.4% | 0.538 | 16.9% |
| rollout_opp (frozen opponent) | - | - | 0.537 | 16.8% |
| env_step | 0.145 | 1.8% | 0.115 | 3.6% |
| rollout_boot | 0.082 | 1.0% | 0.027 | 0.8% |
| gae | 0.052 | 0.6% | 0.025 | 0.8% |
| everything else (8 small kernels) | 0.041 | 0.5% | 0.071 | 2.2% |
| sum of kernels / command-buffer time | 8.284 / 8.339 | 99.3% covered | 3.192 / 3.300 | 96.7% covered |

One profiled run each, with every kernel in its own encoder and other GPU users under 1%. Profiling costs about
10% of SPS on B (34.2M) and little on A (31.4M), and the split matches the unprofiled JSONL split (A: rollout
1.81 / train 6.50 ms; B: rollout 1.18 / train 1.89 ms). An earlier B profile, taken minutes after 30-60% bursts
of other GPU use (not measured during that run), came out at twice these times and was discarded. Per trained sample FlashPPO costs 24.5 ns in A and 28.7 ns
in B (B's minibatches give each of the 40 slices 26 tiles of 32 samples, against 205 in A). B's GPU is busy
3.30 ms of each 3.46 ms iteration; the rest is the blocking wait (`sync_ms` 0.29).

## Phase 0b: GPU clock and power

`sudo powermetrics --samplers gpu_power -i 100 -n 3000` (run by the owner) sampled the GPU every 100 ms while
the harness ran one A and one B on the baseline build. Two A runs from later builds (another benchmark queue)
landed in the same capture.

| window | GPU active | GPU clock | GPU power, median (p10-p90) |
|---|---|---|---|
| A, baseline build (12.5 s) | 100% | 1578 MHz, the top state, in every sample | 13.2 W (12.9-15.1) |
| B, baseline build (9.3 s) | 100% | median 1578 MHz, brief dips to 1224 MHz | 10.0 W (9.8-11.6) |
| A, two later builds | 100% | median 1578 MHz | 14.7-14.9 W |
| desktop only (WindowServer) | 45% | median 785 MHz | 0.4 W |

The GPU holds its top clock for whole runs without throttling, at 10-15 W, so clock and power do not limit
SPS: the time per iteration is set by how much the kernels get done per clock. The later builds draw more power
at the same clock because they keep more of the GPU busy. Caveat: WindowServer took 34-49% of the GPU around
these runs (A still ran at 31.6M, within 1% of its clean median; B at 31.9M, 16% below), so the power figures
include its share; the clock reading does not depend on it.

Raw capture: `bench/logs/phase0b/pm_0b.txt.gz`.

## Phase 0c: FlashPPO slice count (`MP_FLASH_SLICES`, default 40), baseline build

Median SPS of 3 interleaved runs per count, change against 40 in brackets.

| slices | A | B | C |
|---|---|---|---|
| 10 | 21.75M (-31.6%) | 28.39M (-24.9%) | 18.93M (-31.2%) |
| 20 | 32.94M (+3.5%) | 38.06M (+0.7%) | 27.64M (+0.5%) |
| **40** | **31.82M** | **37.78M** | **27.51M** |
| 60 | 32.10M (+0.9%) | 37.11M (-1.8%) | 27.48M (-0.1%) |
| 80 | 32.45M (+2.0%) | 37.43M (-0.9%) | 27.50M (0.0%) |
| 120 | 32.71M (+2.8%) | 36.35M (-3.8%) | 27.33M (-0.6%) |
| 160 | 32.70M (+2.8%) | 35.83M (-5.2%) | 27.47M (-0.2%) |
| 320 | 32.57M (+2.3%) | 34.29M (-9.2%) | 27.18M (-1.2%) |

- 10 slices (10 threadgroups on a 10-core GPU) lose 25-31% everywhere.
- B and C are flat from 20 to 80 slices (within 2%). B, whose minibatch is a quarter of A's, loses steadily
  above 80 (at 320 slices each slice gets 6 tiles of 32 samples).
- A is 2-3.5% faster at every count from 80 to 320 and at 20. The 40-slice A runs also saw the most outside GPU
  use (15-17% against 2-14%), so part of that gap may be contamination. 20 slices are re-tested on the final
  build.
- Learning: A's return is 0.924-0.926 at every count, B's ko_rate 1.000 with Elo 1993-2105 (the slice count
  changes the summation order and so the trajectory; the seed spread is 1470-2270), C's return 19.55-20.15.

Logs: `bench/logs/phase0c/` (stdout of every run).

## Phase 0d: B batch shape, baseline build

| envs x bptt | SPS | vs 8192 x 16 | Elo | win_rate |
|---|---|---|---|---|
| 8192 x 16 (B) | 37.49M |  | 2052 | 0.504 |
| 8192 x 32 | 40.23M | +7.3% | 1564 | 0.474 |
| 16384 x 16 | 41.77M | +11.4% | 1506 | 0.518 |
| 16384 x 32 | 43.30M | +15.5% | 1377 | 0.488 |
| 32768 x 16 | 43.95M | +17.2% | 1394 | 0.502 |
| 32768 x 32 | 44.78M | +19.5% | 1311 | 0.497 |

ko_rate is 1.000 in every cell.

Bigger batches spread each iteration's fixed costs over more steps and gain up to 19%, but at the same step
count they make 2-4x fewer updates, and Elo at 300M steps falls from 2052 to 1311-1564. The benchmark keeps
B's batch, as the task requires.

Logs: `bench/logs/phase0d/`.

## Phase 0e: A env count, and FlashPPO off

A's command with only the env count changed (400M steps, 3 runs each), and with FlashPPO turned off
(`MP_DISABLE_FLASH=1`, the per-kernel training path).

| | SPS | vs 16384 envs | return |
|---|---|---|---|
| 4096 envs | 31.07M | -5.6% | 0.925 |
| 8192 envs | 32.27M | -1.9% | 0.926 |
| **16384 envs (A)** | **32.91M** | | **0.924** |
| 32768 envs | 32.96M | +0.1% | 0.925 |
| 16384 envs, FlashPPO off | 25.39M | -22.8% | 0.925 |

SPS stops rising at 16384 envs: from there each iteration's fixed costs are already spread thin, and
time per step is set by the kernels themselves. FlashPPO is worth 30% on A at this build (25.39M ->
32.91M).

Logs: `bench/logs/phase0e/`.

## Phase 0f: CPU load

A's command run for 1.92B steps (about 60 s) while `yes > /dev/null` processes kept CPU cores busy, one
run each (the M4 has 4 performance and 6 efficiency cores).

| busy cores | SPS | vs idle (first run) | other GPU % during |
|---|---|---|---|
| 0 (first) | 32.12M | | 10.2 |
| 4 | 31.32M | -2.5% | 4.7 |
| 8 | 33.09M | +3.0% | 6.3 |
| 10 (all) | 32.76M | +2.0% | 6.8 |
| 0 (last) | 31.85M | -0.8% | 1.1 |

With 4, 8 or all 10 cores busy, SPS lands within +-3% of the first idle run, with no trend as more cores are
loaded (single runs, so the noise is larger than in the 3-run medians); return is 0.925 in all five. The
trainer is not CPU-bound: the host encodes command buffers and waits. Its sync time per
iteration is 0.005-0.024 ms with up to 8 busy cores and 0.65 ms with all 10, against about 8 ms of GPU
time per iteration (262,144 steps at 32.9M SPS). The CPU is otherwise idle during training; whether CPU
rollout workers (Phase 5) could use it is not tested here.

Logs: `bench/logs/phase0f/`.

## Phase 0g: trained SPS and per-kernel GPU time

- `trained_sps` (JSONL) and `Trained SPS` (final line): counted steps whose samples a learner trains on, per
  second. It equals SPS in A and C; in self-play it is half of SPS, because the frozen opponent's steps are
  counted but not trained on.
- `MP_PROFILE_KERNELS=1` puts each hot kernel in its own compute encoder with GPU timestamps at the encoder
  boundaries (no sudo) and prints GPU ms per iteration for each kernel when the run ends. It covers the GPU
  backend without `--async`. When the variable is unset the trainer encodes exactly as before.
- Cost when off, 3 interleaved runs against the baseline: A 31.82M (-0.1%), B 38.00M (+0.2%), C 26.94M
  (-0.5%), all within run-to-run noise, with identical return, Elo and ko_rate.
- Tests: `python3 -m unittest bench/test_instrumentation.py` (6 tests: trained_sps equals SPS in single-agent
  runs and half of it in self-play, the profile is silent when off, and it covers at least 80% of
  command-buffer time with the expected kernels when on).

## Changes (Phases 1-4)

Each row is one commit. Medians of 3 interleaved runs against the previous commit, in the same session;
learning metrics from the same runs (A and C: final return; B: Elo and ko_rate). B's trained SPS is in
brackets: B counts the frozen opponent's steps, so the learner trains on half of them. "Same weights" means
the weights after 8 iterations of A, B and C match the previous commit byte for byte (`--save`), so return,
Elo and ko_rate are unchanged by construction. The first three change the trajectory (the self-play pipeline
samples opponents one iteration later; the other two change the arithmetic order), and their learning metrics
stay within the seed spread (at the baseline, B's Elo spans 1470-2270 across seeds and C's return
18.21-20.37).

| change | commit | A | B (trained) | C | learning | result |
|---|---|---|---|---|---|---|
| Pipeline the GPU self-play loop | 6ecd93a | 31.73 -> 31.78M (+0.2%) | 38.04 -> 42.80M (+12.5%) (19.02 -> 21.40M) | 27.38 -> 27.20M (-0.7%) | A 0.924; Elo 2052 -> 1997, ko 1.000; C 20.113 | kept |
| FlashPPO's loss on all 8 lanes of a sample | d839b00 | 31.85 -> 35.97M (+12.9%) | 42.67 -> 48.10M (+12.7%) (21.34 -> 24.05M) | 26.85 -> 28.80M (+7.2%) | A 0.925; Elo 2044, ko 1.000; C 19.906 | kept |
| FlashPPO's forward and dX epilogues in registers | 5d9fb43 | 36.28 -> 37.95M (+4.6%) | 48.03 -> 49.27M (+2.6%) (24.01 -> 24.64M) | 29.72 -> 30.14M (+1.4%) | A 0.926; Elo 2167, ko 1.000; C 19.852 | kept |
| FlashPPO specialized with function constants | 75b4711 | 38.12 -> 39.65M (+4.0%) | 49.60 -> 51.26M (+3.3%) (24.80 -> 25.63M) | 30.65 -> 32.07M (+4.6%) | same weights | kept |
| Fused rollout's epilogues in registers | 605c22c | 39.65 -> 40.47M (+2.1%) | 51.26 -> 53.06M (+3.5%) (25.63 -> 26.53M) | 32.07 -> 32.47M (+1.2%) | same weights | kept |
| A timestep's policy slices dispatched concurrently | 4d52812 | 40.47 -> 40.40M (-0.2%) | 53.06 -> 55.72M (+5.0%) (26.53 -> 27.86M) | 32.47 -> 32.88M (+1.3%) | same weights | kept |
| MMA k-loops unrolled (FlashPPO and fused rollout) | 8561f51 | 40.40 -> 42.08M (+4.2%) | 55.72 -> 57.73M (+3.6%) (27.86 -> 28.86M) | 32.88 -> 33.61M (+2.2%) | same weights | kept |
| FlashPPO's obs tile kept in threadgroup memory until stage 5 | ea04778 | 42.10 -> 43.05M (+2.3%) | 57.55 -> 58.79M (+2.2%) (28.78 -> 29.40M) | 33.37 -> 34.28M (+2.7%) | same weights | kept |
| FlashPPO's padding columns skipped in the dW_enc MMA | 7543586 | 43.05 -> 45.64M (+6.0%) | 58.79 -> 61.05M (+3.8%) (29.40 -> 30.52M) | 34.28 -> 34.52M (+0.7%) | same weights | kept |
| dW_enc fragments split across both simdgroup halves | 9478414 | 45.64 -> 46.44M (+1.8%) | 61.05 -> 62.60M (+2.5%) (30.52 -> 31.30M) | 34.52 -> 35.31M (+2.3%) | same weights | kept |
| One-launch rollout (Phase 3 rewrite) | d76ed8d | 46.44 -> 45.34M (-2.4%) | 62.60 -> 57.20M (-8.6%) (31.30 -> 28.60M) | 35.31 -> 34.47M (-2.4%) | same weights | reverted |
| Discrete sampling on all 4 lanes of a row (needs the one-launch commit) | 1a97a49 | 45.34 -> 45.42M (+0.2%) | 57.20 -> 59.56M (+4.1%) (28.60 -> 29.78M) | 34.47 -> 34.54M (+0.2%) | same weights | reverted: still below 9478414 |

The two reverted commits are kept on the local branch `perf/50m-one-launch` (off 9478414), with their tests:
the one-launch path trains exactly as the per-timestep path does (`bench/test_one_launch.py`, 14 tests), and
the 4-lane sampler matches the serial one bit for bit on 32M rows. Why one launch is slower was not profiled
(its policy and env step share one kernel, so the per-kernel profile cannot split them). A likely cause is
that each threadgroup steps through all timesteps in turn, policy then env step, where the per-timestep path
spreads each timestep across the whole GPU; B, which stages both nets in every threadgroup, loses most.

## Phase 1-4 final build (9478414): where the time goes and what limits it

Baseline (cb1ab54) against the final build in one session, 3 interleaved runs each:

| config | baseline | final | change | learning: baseline -> final |
|---|---|---|---|---|
| A | 32.97M | **46.46M** | +40.9% | return 0.924 -> 0.925 |
| B | 38.18M (trained 19.09M) | **62.57M** (trained 31.29M) | +63.9% | Elo 2052 -> 2167, ko_rate 1.000 -> 1.000 |
| C | 27.65M | **35.49M** | +28.3% | return 20.113 -> 19.852 |

Other GPU use was at most 2.6% in every run, and all 18 used runtime MSL shaders. The baseline build predates
the `trained_sps` field; its B trained SPS is half its SPS by definition. A stays above the 0.92 return gate;
B's Elo and ko_rate are at least the baseline's. C's return at the default seed is 1.3% below the baseline's
(19.852 against 20.113); the change came with the two FlashPPO commits that change the arithmetic order
(d839b00, 5d9fb43). Across seeds it is noise (next section). A does not reach 50M. Logs: `bench/logs/final/`.

### C across seeds

C's command with `--seed` 42 (the default) and 1-11, one run per seed and build (training is deterministic for
a seed), interleaved. Different arithmetic sends the same seed down a different path, but the seed still carries
over (the two builds' returns correlate at r = 0.47 across seeds), so the builds are compared seed by seed. This
check first used an unpaired test; see "Corrections" under "B's agents head to head".

| seed | 42 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 20.113 | 20.246 | 20.223 | 19.613 | 18.902 | 20.373 | 19.443 | 19.635 | 18.211 | 18.537 | 19.307 | 20.348 |
| final | 19.852 | 20.695 | 20.020 | 20.352 | 19.438 | 20.092 | 19.350 | 18.701 | 18.410 | 20.414 | 18.615 | 19.826 |

Baseline mean 19.579 (sd 0.731, 18.211-20.373); final mean 19.647 (sd 0.752, 18.410-20.695). The difference,
+0.068 (+0.3%; 95% CI -0.415 to +0.551), is far inside the noise: the final build is higher at 5 of 12 seeds,
and the exact sign-flip test on the per-seed differences gives p = 0.79 (the unpaired test first quoted here gave
0.82). The default seed's -1.3% is about a third of one standard deviation. Logs: `bench/logs/cseed/`.

Per-kernel GPU time (`MP_PROFILE_KERNELS=1`, one run each, other GPU use under 2%), against Phase 0a's profile:

| kernel | A ms/iter: baseline -> final | B ms/iter: baseline -> final |
|---|---|---|
| flash_ppo (training) | 6.435 -> 3.984 (70.8%) | 1.878 -> 1.102 (45.2%) |
| rollout_net (learner policy) | 1.528 -> 1.341 (23.8%) | 0.538 -> 0.464 (19.0%) |
| rollout_opp (frozen opponent) | - | 0.537 -> 0.456 (18.7%) |
| opp_sync | - | 0.180 (7.4%), mostly the gap between command buffers |
| env_step | 0.145 -> 0.142 | 0.115 -> 0.113 |
| everything else | 0.176 -> 0.162 | 0.123 -> 0.124 |
| sum / command-buffer time | 8.284 / 8.339 -> 5.630 / 5.680 | 3.192 / 3.300 -> 2.440 / 2.442 |

What the data says limits A:

- FlashPPO is 71% of A's GPU time. A trained sample costs about 30.6k FLOPs of matrix math (encoder, one 64x64
  block and the heads, forward and backward), so FlashPPO runs at about 2.0 TFLOPS on A and 1.8 TFLOPS on B:
  about half of the 4.0 TFLOPS the M4's simdgroup MMA reached in a microbenchmark, where loads plus MMA ran at
  93% of that peak. The GPU holds its top clock throughout (Phase 0b), so the other half of FlashPPO's time
  is the work around the matrix math: activation epilogues, the PPO loss, reductions and the barriers between
  its five stages. Every change that paid cut that work (loss on 8 lanes +12.9% on A, padding columns skipped
  +6.0%, epilogues in registers +4.6%); giving the kernel more threadgroups per core did not (+1.6-2.2% of
  kernel time at best, see below).
- The rollout policy is 24% of A's GPU time and 38% of B's (two nets). Launch count is not its limit: running
  the whole rollout as one launch was slower.
- Not limits: GPU clock and power (Phase 0b), the CPU (0f), and A's batch size (0e: no gain past 16384 envs).
- 50M on A needs 5.24 ms per iteration against 5.64 ms now: 0.4 ms less, for example FlashPPO 10% faster or
  the rollout 30% faster.

## Tried and not kept

| change | measured | result |
|---|---|---|
| FlashPPO reads its weights from device memory, so threadgroup memory drops to 15,104 B and more groups fit per core | FlashPPO 5.35 -> 5.81-5.87 ms on A at every slice count 20-120; SPS 36.1M -> 33.6-33.9M | reverted |
| FlashPPO with threadgroup memory allocated at dispatch, 26,368 B (2 groups per core) | FlashPPO +1.6% (A), +2.2% (B) against the same kernel at 31,488 B; changing only the allocation size: 4.69-4.70 ms at 26,368 B against 4.61-4.63 ms at 31,488 B | reverted: occupancy is not FlashPPO's limit |
| Half-precision sigmoid in FlashPPO | FlashPPO +2.0% (A), +2.3% (B), +3.1-3.9% (C) | reverted |
| Compact head rows in FlashPPO (heads at row stride 8 when there are at most 7 actions) | FlashPPO -1.2 to -1.9% | under the 2% bar, reverted |
| Head bias gradients summed across simdgroups | no gain over compact heads | reverted |
| Stage-5 padding skip with runtime loop bounds | FlashPPO 6-7% slower | replaced by constant bounds (commit "skip FlashPPO's padding columns") |
| Fused rollout reads weights from device memory instead of copying them every timestep | rollout_net 1.407 -> 1.627 ms (+15.6%) on A; one run: A -4.5%, B -7.8% | reverted |
| One-launch rollout prototype with device-read weights | one run: A 40.2M -> 39.9M, B 53.4M -> 51.5M | replaced by the staged version |
| Padded threadgroup row strides (68 or 72 halves) for the MMA loads | microbenchmark: loads + MMA run at 93% of MMA peak at strides 64, 68 and 72 alike | not applied |
| Half-precision MMA accumulators | microbenchmark: same throughput as float accumulators | not applied |
| Size-optimized shader compile (`MTLLibraryOptimizationLevelSize`, the runtime form of `-Os`) for the network and env libraries | no change | not applied |
| Skip the frozen opponent's per-iteration fp16 weight sync | no SPS change: its 0.09 ms in the profile was the gap between command buffers | not applied |
| `h` suffix on half literals | none in the hot kernels | nothing to change |
| copy_f16 with one thread per value; grad_norm_sq_p1 sizing; GAE in its own encoder | profiled: copy_f16 0.011 ms, grad_norm_sq_p1 0.008-0.023 ms per iteration, GAE's encoder only on measurement iterations | below the 2% bar by construction, not changed |
| FlashPPO at 20 slices instead of 40 (`MP_FLASH_SLICES=20`), re-tested on the final FlashPPO kernel (measured on 1a97a49, whose training kernel is 9478414's) | A -1.0%, B 0.0%, C -0.1% | not applied; the default stays 40 |

## Phase 5: the CPU trains part of every batch

Phase 0f found the CPU idle during training: the host encodes command buffers and waits. On the Phase 1-4 build
FlashPPO is 71% of A's GPU time and the env step 2.5% (profile above), so Phase 5 gives the CPU part of the
training rather than env steps. Commits fe7f0ec, 8458d89 and 9670175 carry the details.

- `CpuPpo` (src/cpu_ppo.mm) runs FlashPPO's forward pass, PPO loss and backward pass on a range of a
  minibatch's samples, on 9 threads (all cores but one). The matrix products go through Accelerate's
  `cblas_sgemm`, which runs on the CPU's matrix unit (SME); the activations and the loss run on NEON, 4 samples
  per vector. It writes one more partial-gradient row, which `flash_ppo_reduce` adds to the GPU slices' rows.
  The reduce still divides by the number of samples the update trained, and every sample is trained once per
  epoch.
- `CpuPpoShare` (src/cpu_share.mm) hands work between the two without an event wait inside a command buffer
  (one costs the GPU 180-250 us on the M4, against 0.3 us for the boundary between two committed command
  buffers). The GPU's part of a split minibatch runs in a command buffer of its own that ends with a signal; the
  reduce starts a buffer that is enqueued in order but committed by the share's thread once the CPU's row is
  written. A controller sets each split from the measured GPU and CPU times, so that the CPU finishes a margin
  before the GPU's part ends.
- The tail of each iteration's first minibatch is deferred: the CPU trains it from the end of that iteration
  through the next iteration's rollout, and the next iteration's first update adds its gradient row. Those
  samples are trained once, with weights one iteration newer than the policy that collected them (PPO's ratio
  and clipping account for that). The last iteration defers nothing. The rollout alternates between two
  buffers, so the GPU fills one while the CPU reads the other.
- Switches: `MP_CPU_SHARE=0` turns the share off (training is then reproducible run to run again), and a
  fraction fixes the CPU's part; `MP_CPU_LAG=0` keeps the share but defers nothing; `MP_CPU_THREADS` sets the
  threads; `MP_CPU_SHARE_DEBUG=1` prints the splits and waits when a run ends. The share runs in the GPU
  backend's pipelined loop with FlashPPO and one policy (self-play included), not with `--async`, distributed
  training or a KL reference.

The split follows timing, so training is no longer bit-reproducible run to run. Each Phase 5 commit's learning
was therefore checked across 12 seeds (42 and 1-11, one run per seed and build; exact sign-flip test on the
per-seed differences). The first version of this section used an unpaired test, which ignores that both builds
ran the same seeds; the p-values here are the paired ones, and "Corrections" under "B's agents head to head"
lists both.

### Changes (Phase 5)

Each row is one commit, in the format of the Phase 1-4 table: medians of 3 interleaved runs against the previous
commit, in the same session. Learning is the 12-seed comparison against the previous commit (means; A in fe7f0ec:
its 3 benchmark runs). Each row's "before" was measured again in its own session, so it differs from the row
above's "after" by the drift between sessions (up to 4.4%, on B).

| change | commit | A | B (trained) | C | learning | result |
|---|---|---|---|---|---|---|
| The CPU trains part of each FlashPPO minibatch | fe7f0ec | 46.52 -> 54.08M (+16.2%) | 62.58 -> 63.84M (+2.0%) (31.29 -> 31.92M) | 35.67 -> 41.48M (+16.3%) | A 0.925 in all 3 runs; Elo 1815 -> 1904 (p = 0.36), ko 1.000 in all 24 runs; C 19.647 -> 19.473 (p = 0.33) | kept |
| The first minibatch's CPU part trained one iteration late | 8458d89 | 55.23 -> 60.45M (+9.5%) | 66.13 -> 74.17M (+12.2%) (33.06 -> 37.08M) | 41.50 -> 45.94M (+10.7%) | A 0.925 -> 0.925; Elo 1795 -> 1808 (p = 0.89), ko 1.000; C 19.621 -> 20.290 (p = 0.009) | kept |
| CpuPpo's loss and activations vectorized | 9670175 | 59.41 -> 60.65M (+2.1%) | 70.87 -> 74.34M (+4.9%) (35.44 -> 37.17M) | 46.01 -> 47.96M (+4.2%) | A 0.925 -> 0.925; Elo 1695 -> 1748 (p = 0.10), ko 1.000; C 20.263 -> 20.149 (p = 0.13) | kept |
| A first minibatch whose update would have no samples is not split | 1132756 | 63.19 -> 61.72M (-2.3%); order reversed: 62.54 -> 63.80M (+2.0%) | 77.02 -> 76.97M (-0.1%) (38.51 -> 38.48M) | 49.14 -> 49.02M (-0.2%) | A, B and C never reach the changed code; seed 42: A 0.924 -> 0.925, Elo 2080 -> 2105, ko 1.000, C 20.016 -> 20.254 | kept: bug fix |

The last row fixes a bug that a read-only review of the first three commits found (see "Correctness checks"). With
minibatches of 45 samples or fewer at the default share (213 or fewer at `MP_CPU_SHARE=0.85`), the GPU's part of a
first minibatch rounded down to no 32-sample tile. At iteration 0, with nothing deferred yet, the update then
averaged over zero samples, and the run stopped with "NaN detected at iteration 1". `bench/test_cpu_share.py`
covers it. A, B and C have 32,768 samples per minibatch or more, so they run the same code as at 9670175. The
fix ran second in every round of its session, and the build that ran second was slower in both orders, so
A's -2.3% and +2.0% are the run order.

### Final build (1132756) against the baseline

Baseline (cb1ab54), the Phase 1-4 final build (9478414) and the final build in one session, 3 interleaved runs
each:

| config | baseline | Phase 1-4 (9478414) | final (1132756) | final vs baseline | final vs Phase 1-4 | learning: baseline -> final (seed 42) |
|---|---|---|---|---|---|---|
| A | 32.96M | 46.47M | **63.71M** | +93.3% | +37.1% | return 0.924 -> 0.925 |
| B | 37.96M (trained 18.98M) | 62.28M (trained 31.14M) | **76.83M** (trained 38.42M) | +102.4% | +23.4% | Elo 2052 -> 2083, ko_rate 1.000 -> 1.000 |
| C | 27.34M | 35.30M | **49.06M** | +79.4% | +39.0% | return 20.113 -> 20.164 |

The final build's runs: A 64.91 / 63.71 / 63.35M, B 76.83 / 76.12 / 76.99M, C 49.36 / 48.36 / 49.06M. Other
processes used at most 2.0% of the GPU during any of the 27 runs, and all of them used runtime MSL shaders. A
and B pass 50M. C does not: its median is 49.06M and its best run 49.36M. B's SPS counts the frozen opponent's
steps; its learner trains on 38.42M samples per second, twice the baseline's 18.98M.

Logs: `bench/logs/phase5-final/` (the 27 runs above), `bench/logs/phase5-seeds/` (the 72 seed runs below;
build `final` there is 9670175), `bench/logs/phase5-profile/` (the 3 profiled runs).

### Learning across seeds

Each config's command with `--seed` 42 (the default) and 1-11, one run per seed and build, interleaved:
the baseline against 9670175, which runs the same code as the final build at A, B and C's sizes.

A, final return:

| seed | 42 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.924 | 0.924 | 0.924 | 0.925 | 0.925 | 0.925 | 0.925 | 0.925 | 0.925 | 0.924 | 0.924 | 0.925 |
| final | 0.926 | 0.926 | 0.925 | 0.926 | 0.926 | 0.925 | 0.925 | 0.925 | 0.925 | 0.925 | 0.926 | 0.924 |

B, Elo:

| seed | 42 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 2052 | 2270 | 1470 | 1872 | 2023 | 1501 | 1503 | 1483 | 1496 | 2096 | 1998 | 2365 |
| final | 2118 | 1850 | 1463 | 1880 | 1478 | 1484 | 1484 | 1479 | 1449 | 1892 | 1600 | 1964 |

C, final return:

| seed | 42 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 20.113 | 20.230 | 20.221 | 19.615 | 18.902 | 20.373 | 19.443 | 19.635 | 18.211 | 18.555 | 19.307 | 20.346 |
| final | 19.955 | 20.418 | 19.926 | 20.186 | 20.273 | 20.473 | 20.312 | 20.365 | 19.857 | 19.656 | 20.322 | 20.203 |

- A: every run returns 0.924-0.926 (gate: at least 0.92). The means differ by 0.001 (0.925 both): the final
  build is higher at 7 seeds, lower at 1 and level at 4 (paired p = 0.047; the unpaired test first quoted here
  gave 0.014).
- B: ko_rate is 1.000 in all 24 runs. The mean Elo is 1678 against 1844 (-9.0%; sd 243 and 336). **This
  bullet first called the difference not significant (p = 0.18). That was wrong:** the test treated the two
  builds as independent samples, but both trained at the same seeds and a seed carries over (the builds' Elo
  correlates at r = 0.77 across seeds). Paired by seed, the final build is lower at 10 of 12 seeds: mean
  difference -166 (95% CI -303 to -29), exact sign-flip p = 0.025, sign test p = 0.039. An outside review caught
  the mistake. "B's agents head to head" below retests B on 48 fresh seeds and plays the agents against each
  other. B's Elo rates the learner against a pool of its own past snapshots, and in both builds a run ends in
  one of two groups, near 1450-1600 or near 1850-2370: 7 of 12 baseline runs end in the upper group, against 5
  of 12 final runs. Each Phase 5 commit's own sweep showed no drop (paired: +89, +13 and +53), but 12 seeds
  cannot resolve a difference of this size. On 48 fresh seeds the trainer's Elo is 88 lower again (p = 0.044),
  and the drop traces to the deferred part.
- C: the mean return is 20.162 against 19.579 (+3.0%; higher at 9 of 12 seeds, paired p = 0.013, the same as
  the unpaired test), with a third of the baseline's spread (sd 0.255 against 0.727). The gain came with the
  deferred part (8458d89: 19.621 -> 20.290, paired p = 0.009).

### Where the time goes in the final build

These figures come from one run of each config with `MP_PROFILE_KERNELS=1` and `MP_CPU_SHARE_DEBUG=1`. The
profile puts each kernel in its own encoder, and that costs speed (these runs: A 60.90M, B 65.38M, C 45.97M),
so the times show proportions, not the benchmark's speed. The Phase 1-4 columns are from that build's profile
above.

| kernel, GPU ms per iteration | A: Phase 1-4 -> final | B: Phase 1-4 -> final | C: final |
|---|---|---|---|
| flash_ppo (the GPU's part of training) | 3.984 -> 2.503 | 1.102 -> 0.749 | 2.892 |
| rollout_net (learner policy) | 1.341 -> 1.398 | 0.464 -> 0.459 | 1.737 |
| rollout_opp (frozen opponent) | - | 0.456 -> 0.455 | - |
| opp_sync | - | 0.180 -> 0.002 | - |
| env_step | 0.142 -> 0.172 | 0.113 -> 0.116 | 0.766 |
| everything else | 0.162 -> 0.182 | 0.124 -> 0.127 | 0.222 |
| sum / command-buffer time | 5.630 / 5.680 -> 4.255 / 4.289 | 2.440 / 2.442 -> 1.908 / 2.000 | 5.617 / 5.678 |

The CPU share in the same runs. "In-step" jobs train part of a minibatch alongside the GPU; "deferred" jobs
train the first minibatch's tail during the next iteration. A has one minibatch, so it has only deferred jobs.

| config | job | jobs | CPU's share of the minibatch | CPU ms per job | GPU part ms per job | GPU waited for the CPU | CPU done before the GPU part ends |
|---|---|---|---|---|---|---|---|
| A | deferred | 1523 | 0.407 | 3.667 | 2.505 | 72 jobs (4.7%), 9.3 us each | 476 us |
| B | in-step | 2288 | 0.102 | 0.200 | 0.509 | 94 jobs (4.1%), 2.3 us each | 247 us |
| B | deferred | 2287 | 0.623 | 0.838 | 0.240 | 97 jobs (4.2%), 4.1 us each | 348 us |
| C | in-step | 915 | 0.245 | 1.386 | 1.842 | 46 jobs (5.0%), 7.1 us each | 388 us |
| C | deferred | 914 | 0.576 | 3.117 | 1.059 | 51 jobs (5.6%), 11.1 us each | 439 us |

The CPU trains 41% of A's samples, 36% of B's learner samples and 41% of C's.

### What limits the final build

- The GPU is busy for over 99% of each iteration: command-buffer time against wall time per iteration, in the
  profiled runs. It stays in its top clock state (1578 MHz) in every 100 ms sample with the share on. That
  was measured with IOReport counters, no sudo: on A the GPU drew 16.8 W and the CPU 19 W, against 15.6 W
  and 0.3 W with the share off.
- The CPU's jobs fill 85% of A's iteration, 79% of C's and 52% of B's. Each job ends 0.25-0.48 ms before the
  GPU part it pairs with. That gap is the controller's safety margin: it grows 25 us after every job in which
  the GPU waited more than 5 us for the CPU and shrinks 1 us after every other job, which holds such waits
  near 1 job in 26 (4%). In B's in-step jobs the margin is half of the 0.51 ms GPU part, and the CPU takes 10%
  of those minibatches. CPU job times that varied less would let the margin shrink.
- Busy CPU cores slow the GPU's own work. A's rollout policy takes 1.398 ms per iteration here, against 1.341
  ms in the Phase 1-4 profile. With the share off, 9 threads of register-only FMA on the CPU raised the
  trainer's rollout time on A from 1.505 to 1.586 ms (+5%), and 9 threads running CpuPpo raised it to 1.693 ms
  (+12%). The cause was not isolated. It is not the GPU clock (above), and it is not memory traffic: CPU chunks
  of 256 rows cut the efficiency cores' fabric traffic from 34 to 9 GB/s (IOReport memory-controller counters)
  with no change in SPS (64.8M against 64.4M on A).
- The CPU's matrix unit. Accelerate's `cblas_sgemm` runs the CPU's matrix products on SME. Measured outside
  the trainer on A's shape, CpuPpo trains 7.4M samples/s on 1 thread, 19.7M on 3, 22.8M on 4 and 30.8M on 9.
  The performance cores' unit is saturated at about 3 threads, and each efficiency-core thread adds about 2M
  samples/s. On one thread the matrix products alone run at 1.07 TFLOPS, about half of the unit's fp32 peak,
  because A's products are small (16 inputs to the encoder, 5 head outputs). Hand-written SME kernels were not
  tried.
- C needs about 2% more to reach 50M.

### Correctness checks

- `make` builds with zero shader warnings. `--test-grad` gives 440 PASS / 0 FAIL, `--test-env` 5/5, and the
  Python tests 13/13 (`bench/test_instrumentation.py`, `bench/test_gpu_foreign.py`,
  `bench/test_selfplay_pipeline.py`, `bench/test_cpu_share.py`).
- SPS is counted as at the baseline. The formula (`m.total_sps`), the steps per iteration (`B * T`) and the
  start of the timing window (`t_global_start`, just before the training loop) are the same lines as in
  cb1ab54. The commands, network, obs, epochs and minibatches are unchanged, and every collected sample is
  trained once per epoch, the CPU's part included.
- A read-only code review of fe7f0ec, 8458d89 and 9670175 checked these areas:
  - ordering between CPU jobs and GPU command buffers: ready signals, the shared gradient row, the deferred
    job's inputs, the rollout slots and the permutation copies;
  - that each sample is trained once and the reduce averages over the right count;
  - the CPU's loss and gradients against FlashPPO's;
  - shutdown and hangs;
  - the SPS formula.

  The review found the small-minibatch bug fixed in 1132756 and two other points.
  - The release uses one CPU training thread if `std::thread::hardware_concurrency()` reports zero.
    This avoids an unsigned wraparound in the experimental build.
  - The C++ parity test covers one in-step CPU job. Every A, B and C run and the seed sweeps exercise the
    deferred job; `bench/test_cpu_share.py` covers a minibatch the CPU trains alone.

### Tried and not kept (Phase 5)

| change | measured | result |
|---|---|---|
| CPU chunks sized by the rows left per thread (64-1024 rows) instead of about 3 per thread | CPU alone +7% on a 262k-sample job, +0.8% on 8k; end to end A +0.1%, B -0.9%, C -0.5% | under the 2% bar, reverted |
| Ready signal as a flag word that the GPU's last kernel stores to shared memory, instead of the shared event | the CPU sees the flag 38 us before the event (median), but 45% of the 1 MB the same buffer wrote just before was still stale then, in 25 of 25 runs | not usable: the flag does not order the buffer's other writes |
| CpuPpo's backward writes over two activation arrays (4 arrays per thread instead of 6) | A -1.1%, B +3.7%, C +0.4%, with 3-9% other GPU use during the runs | not a clear 2% gain, reverted |
| CPU threads 8, 9 (default) or 10 (`MP_CPU_THREADS`), two interleaved rounds | within run-to-run noise; no setting ahead on all three configs | default kept |
| CPU chunks of 128, 256 or 512 rows (default 512), three interleaved rounds | A within 1.6% across sizes in each round (all three drifted from about 64M to 59M over the rounds), B no trend, C about 46.6 / 47.2 / 47.4M | default kept |
| Discrete sampling on all 4 lanes of a row in the per-timestep fused rollout (ported from 1a97a49) | A +0.1%, B +1.1%, C +0.5%; weights after 8 iterations identical to 9670175's on A, B and C (share off) | under the 2% bar, not kept |
| Rollout in two halves of the envs, each half's env step beside the other half's policy (one policy, one agent per env, so not B) | C's rollout 2.418 -> 2.295 ms with the share off; with it A +0.4%, B -0.1%, C +0.1%; weights identical | under the 2% bar, not kept |
| FlashPPO at 20, 30 or 60 slices instead of 40, with the share on (two interleaved rounds) | 20: A +1.5%, B +0.2%, C -3.3%; 30: -1.8%, -1.6%, -4.1%; 60: -0.9%, -4.4%, -2.4% | default (40) kept |

## Duel Arena head-to-head study on 48 fresh seeds

The 12-seed check under "Learning across seeds" first called B's Elo drop not significant (unpaired p = 0.18).
An outside review pointed out that both builds trained at the same seeds: paired by seed, the final build is lower
at 10 of 12 (p = 0.025). The trainer's Elo is also a weak measure of strength. Each run rates its learner against
a pool of its own past snapshots, starting at 1000, so two runs' Elo are on different scales. This check retrains
B on 48 fresh seeds under the baseline, the final build and variants of the final build that switch parts of the
CPU share off. The [study directory](logs/h2h-b48/README.md) includes the plan, training logs, game scores,
analysis scripts and reports. Reproducing the analysis requires only Python. New matches require trained checkpoints.

**Findings.** At equal steps, F scored 0.469 against A0 (95% CI 0.435 to 0.504, about −21 Elo).
The planned test gave p = 0.079. The rank tests (sign p = 0.008, Wilcoxon p = 0.020), the trainer's
Elo (−88, p = 0.044) and the control runs also pointed toward weaker agents with deferred updates.
PPO clipped 2.5 times as many samples in the deferred mode. With same-iteration updates, FL reached
1.76× the throughput of A0 and scored 0.497 against it (95% CI 0.462 to 0.532).

### Design

Written in the [study plan](logs/h2h-b48/PLAN.md) before any run. The follow-up condition FC was added to the plan after the first four
conditions' results, before its own runs.

| condition | build and switches | what it isolates |
|---|---|---|
| A0 | baseline cb1ab54 | |
| F | 1132756 with deferred CPU work (`MP_CPU_LAG=1` in this release) | |
| FL | `MP_CPU_LAG=0` (current self-play default) | the CPU share without the deferred part |
| FS | final, `MP_CPU_SHARE=0` | the Phase 1-4 changes: trains bit-identically to 9478414 (checked on B for 16 iterations) |
| FC | final, `MP_CPU_SHARE=0.62 MP_CPU_LAG=0` | the CPU trains 62% of every minibatch in step (the deferred job's share of the first minibatch), and nothing is stale |

- **Training:** B's command (300M steps) with `--seed S --save CKPT`, for seeds 1000-1047, which no earlier check
  used. One run per seed and condition.
  - A0, F, FL and FS ran in a random order inside each seed's block: 192 runs through bench.sh, with its lock
    and GPU-quiet check. FC's 48 runs followed.
  - All 240 runs finished: NaNs=NO, 300,023,808 steps, ko_rate 1.000, runtime MSL shaders, other GPU use at
    most 4.9%, Low Power Mode off.
- **Head to head:** `--eval X --eval-opp Y --num-envs 4096 --episodes 81920 --seed E --stochastic` plays 81,920
  games between two saved agents, both sampling their actions as in training. Deterministic (argmax) play is the
  second mode.
  - Each pairing is played in both seat orders with the same eval seed, and the two are pooled. Score =
    (wins + draws / 2) / games.
  - The referee is the baseline binary with a copy of the arena that also counts seat 0's wins and losses. The
    dynamics are unchanged: the copy reproduces win_rate and ko_rate exactly, and the final build's binary gives
    the same results.
  - An eval keeps the first 81,920 games the GPU reports, so a replay can move a 3-decimal field by 0.001. All
    evals ran one at a time.
- **Statistics:** one value per training seed. The 81,920 games only fix each seed's value: replaying a pairing
  with another eval seed moves it by 0.0007 on average.
  - Tests and intervals: a two-sided sign-flip permutation test (1,000,000 random flips for the primary test),
    95% intervals by t and by BCa bootstrap over seeds, and the Wilcoxon signed-rank and sign tests.
  - The primary test is F against A0 at the same seed, stochastic.
  - The isolation contrasts use Holm's correction: over five contrasts, and over the follow-up's two.

### Results

| | A0 baseline | F deferred | FL release default | FS no CPU share | FC 62% in step |
|---|---|---|---|---|---|
| SPS, median of 48 runs | 38.02M | **76.39M (2.01x)** | 66.80M (1.76x) | 62.55M (1.65x) | 34.60M (control only) |
| wall time per 300M-step run | 7.89 s | 3.93 s | 4.49 s | 4.80 s | |
| score against A0 at the same seed (95% CI, t) | | **0.469 (0.435-0.504)** | 0.497 (0.462-0.532) | 0.509 (0.476-0.543) | 0.488 (0.451-0.524) |
| Elo equivalent (95% CI) | | -21 (-45 to +3) | -2 (-27 to +22) | +7 (-17 to +30) | -9 (-34 to +17) |
| p (sign-flip) | | 0.079 | 0.85 | 0.58 | 0.51 |
| trainer's Elo: mean (paired difference to A0, p) | 1785 | 1697 (-88, 0.044) | 1766 (-19, 0.67) | 1779 (-6, 0.86) | 1802 (+17, 0.65) |
| runs ending in the low mode (below) | 13 | 16 | 12 | 11 | 13 |

FC is slower than the baseline because the GPU waits for the CPU; it is a learning control only.

**Head to head in detail.** Stochastic play, both seat orders pooled, means over 48 seeds:

| pairing | what differs | score (95% CI: t; BCa) | Elo | wins / draws / losses | p sign-flip | p Holm | seeds above 0.5 (sign test p) | p Wilcoxon |
|---|---|---|---|---|---|---|---|---|
| F vs A0 | all of it (primary) | 0.469 (0.435-0.504; 0.434-0.500) | -21 | 0.162 / 0.614 / 0.224 | 0.079 | | 14 of 47 (0.008) | 0.020 |
| FS vs A0 | Phase 1-4 | 0.509 (0.476-0.543; 0.479-0.543) | +7 | 0.195 / 0.629 / 0.176 | 0.58 | 1.00 | 23 of 44 (0.88) | 0.50 |
| FL vs FS | the CPU share | 0.493 (0.481-0.506; 0.481-0.505) | -5 | 0.146 / 0.695 / 0.160 | 0.27 | 0.81 | 21 of 46 (0.66) | 0.22 |
| F vs FL | the deferred part | 0.474 (0.446-0.502; 0.439-0.495) | -18 | 0.148 / 0.651 / 0.201 | 0.063 | 0.25 | 19 of 48 (0.19) | 0.13 |
| F vs FS | share and deferred part | 0.466 (0.438-0.494; 0.435-0.491) | -24 | 0.149 / 0.634 / 0.217 | 0.017 | 0.084 | 11 of 47 (0.0003) | 0.0009 |
| FL vs A0 | | 0.497 (0.462-0.532; 0.463-0.531) | -2 | 0.181 / 0.631 / 0.188 | 0.85 | 1.00 | 21 of 48 (0.47) | 0.50 |
| FC vs FS | the CPU's arithmetic on 62%, nothing stale | 0.487 (0.466-0.508; 0.460-0.503) | -9 | 0.154 / 0.665 / 0.180 | 0.24 | 0.27 | 22 of 45 (1.00) | 0.50 |
| F vs FC | staleness | 0.473 (0.437-0.509; 0.437-0.506) | -19 | 0.162 / 0.623 / 0.216 | 0.14 | 0.27 | 14 of 47 (0.008) | 0.054 |

- **Draws:** every draw is a double knockout. No game ran to the 128-step limit.
- **Seat bias:** seat 0's mean score is 0.494-0.495 per pairing and 0.4933 over all 11,040 evals. Seat 1 has an
  edge of about 5 Elo, which the seat swap cancels.
- **Two kinds of interval:** the BCa intervals run narrower than the t intervals here, because the two modes give
  the data heavy tails. Where an interval and the permutation test disagree (F vs FL), the test is the one the plan
  names. The primary BCa interval's upper end is 0.5002, and other bootstrap seeds give up to 0.5008. Like the
  t interval, it does not exclude 0.5.
- **Per-seed spread:** F's per-seed scores against A0 have a median of 0.496 (quartiles 0.447-0.509). 32 of 48
  lie within 0.45-0.55; three are below 0.2 and one is above 0.8: those are seeds whose two agents ended in
  different modes.
- **Deterministic play gives the same picture:** F vs A0 0.466 (p = 0.076); F vs FS 0.464 (p = 0.026, Holm 0.13);
  F vs FL 0.471 (p = 0.065); F vs FC 0.470 (p = 0.13); FL vs A0 0.497; FS vs A0 0.508; FL vs FS 0.494; FC vs FS
  0.488 (p = 0.31).

**Elo distributions.** B's agents end in one of two modes. In the low mode, an agent ends training near Elo
1450, scores 0.26-0.27 against the field, and draws 92% of its games against another low-mode agent. The mode
mostly follows the seed: 10 seeds end low under all of A0, F, FL and FS, and 31 under none.

Trainer's Elo at the end, runs per bin:

| Elo | 1400-1500 | 1500-1700 | 1700-1900 | 1900-2100 | 2100-2800 |
|---|---|---|---|---|---|
| A0 | 13 | 7 | 11 | 10 | 7 |
| F | 16 | 10 | 14 | 4 | 4 |
| FL | 12 | 9 | 16 | 6 | 5 |
| FS | 11 | 8 | 12 | 12 | 5 |

The round robin played all 96 A0 and F agents against each other: 4,560 pairings in both seat orders,
stochastic. Bradley-Terry ratings put them on one Elo scale, with draws as half wins and the mean A0 agent at 0:

| rating | -217 to -200 | -75 to 0 | 0 to 50 | 50 to 100 | 100 to 157 |
|---|---|---|---|---|---|
| A0 | 13 | 3 | 2 | 21 | 9 |
| F | 16 | 2 | 4 | 18 | 8 |

- The F - A0 rating, paired by seed, is -22 (95% CI -50 to +6), p = 0.125.
- Every F agent against every A0 agent (2,304 pairings) scores 0.474 (-18 Elo). The 95% CI from a two-way
  bootstrap over seeds is 0.440 to 0.506; the permutation p, swapping labels within seeds, is 0.127.
- The trainer's Elo follows the rating (Spearman 0.65 over the 96 agents), mostly through the two modes.

**Where the cost comes from.** The trainer's Elo along the run, paired by seed (mean difference, 95% BCa CI,
sign-flip p):

| steps | F - FL | F - FC | FL - A0 | FC - A0 | FS - A0 |
|---|---|---|---|---|---|
| 21M | -5 (-6 to -4), p < 0.001 | -6 (-7 to -4), p < 0.001 | +3 (-1 to +7) | +4 (0 to +7) | +3 (-1 to +7) |
| 50M | -9 (-11 to -7), p < 0.001 | -9 (-11 to -8), p < 0.001 | +4 (0 to +7) | +4 (0 to +8) | +3 (-1 to +7) |
| 75M | -19 (-26 to -13), p < 0.001 | -16 (-22 to -11), p < 0.001 | +3 (-3 to +9) | +1 (-5 to +6) | +5 (-1 to +11) |
| 101M | -27 (-43 to -14), p < 0.001 | -20 (-35 to -10), p = 0.001 | +8 (-6 to +23) | +1 (-14 to +16) | +6 (-9 to +20) |
| 151M | -18 (-45 to +11), p = 0.21 | -27 (-59 to +7), p = 0.125 | +5 (-32 to +36) | +13 (-17 to +44) | +10 (-20 to +36) |
| 226M | -37 (-74 to +7), p = 0.074 | -63 (-117 to -14), p = 0.019 | -23 (-89 to +33) | +3 (-52 to +49) | -14 (-54 to +32) |
| 300M | -68 (-123 to -10), p = 0.020 | -105 (-186 to -39), p = 0.006 | -19 (-110 to +64) | +17 (-56 to +87) | -6 (-65 to +61) |

These come from the per-iteration logs (Elo to 0.1). The trainer's final line rounds Elo, so end-of-run numbers
elsewhere in this section can differ by 1 (F - FL: -69).

- **The deferred part slows learning from the start.** F trails both builds that defer nothing (FL and FC) at
  every point from 21M to 101M steps, at p ≤ 0.001. Later the runs split into the two modes and the spread grows.
  FL, FC and FS track the baseline throughout: 1-8 Elo ahead of it to 101M, significant only for FC at 50M
  (p = 0.037). All four faster conditions start 7 Elo ahead of A0 at 4M steps. FS shows the same offset, so it
  comes from the Phase 1-4 changes, and it is gone by 10M.
- **The mechanism is staleness, not the CPU's arithmetic.** FC has the CPU compute 62% of every update with
  nothing stale, and it learns like FS and FL. In the logs (which count the CPU's samples), F's clip fraction over
  the first 101M steps is 0.0052, against 0.0021 for A0, FL, FS and FC; F's is higher than FL's and FC's at all
  48 seeds. F's approximate KL is 0.00058 against 0.00027. For B, the deferred job is about 62% of the first
  minibatch, so about 31% of each iteration's learner samples are trained with weights one iteration (two updates)
  newer than the policy that collected them. The likely reading of the doubled clip fraction is that those
  samples' probability ratios have moved further, so PPO clips more of them.
- **Modes** (exploratory, not in the plan): F's agents end low at 16 seeds, against 11-13 for the others.
  - Against FL: F ended low and FL high at 4 seeds, never the reverse (exact McNemar p = 0.125). Where both
    escaped (32 seeds), F scored 0.497 against FL. Most of F's deficit against FL is therefore runs that did not
    escape the low mode.
  - Against A0: 4 seeds F low and A0 high, 1 the reverse, and 0.478 where both escaped (31 seeds, p = 0.059).
- **One agent against several** (exploratory): F's mean score against the agents of all four other conditions at
  the same seed is 0.4705 (95% CI 0.446 to 0.495; -20 Elo, CI -38 to -4; p = 0.016). A0 against FS, FL and FC
  averages 0.502 (+1 Elo, CI -21 to +24).

### What this means

- **The speed is real.** Over 48 runs each, the final build trains B 2.01x as fast as the baseline: 76.39M against
  38.02M SPS, 3.93 s against 7.89 s per 300M steps, with the same steps, envs, epochs and minibatches.
- **Strength is probably about 20 Elo lower at the same step count.** The final build's agents score 0.469 against
  the baseline's (-21 Elo, 95% CI -45 to +3).
  - The planned test alone does not reach 5% (p = 0.079).
  - The other measures agree: the rank tests on the same 48 seeds (p = 0.008 and 0.020), the trainer's Elo on
    fresh seeds (p = 0.044) and pooled with the first 12 (p = 0.005), and F's deficit against each variant without
    the deferred part (-18 to -24 Elo).
  - A loss larger than about 45 Elo is unlikely; no loss at all is not ruled out.
- **The deferred part is the cause, through staleness.** Its effect on early learning is clear (p ≤ 0.001 at
  every point to 101M, against two different controls). Its effect on final strength is about -18 to -24 Elo
  against the three controls, each short of significance after Holm.
- **The rest is clean within the intervals.** The CPU share without the deferred part: FL vs FS -5 Elo (95% CI
  -13 to +4). The CPU computing most of the update: FC vs FS -9 (-24 to +6). The Phase 1-4 changes: FS vs A0 +7
  (-17 to +30). Even so, losses down to those intervals' lower ends (13-24 Elo) are not excluded.
- **The trade-off.**
  - Keeping the deferred part: 2.01x at a probable cost of about 20 Elo on B at equal steps.
  - Turning it off with `MP_CPU_LAG=0`: 1.76x, with a score close to the baseline (-2 Elo, 95% CI -27 to
    +22).
  - In its own 12-seed sweep (8458d89), the deferred part left A's return unchanged (0.925) and raised C's by
    3.4% (paired p = 0.009), so its effect depends on the config.
  - It was not tested whether the final build, given the same wall time (twice the steps), ends stronger than
    the baseline.
- **Limits.**
  - 48 seeds pin the primary score to about ±0.035 (±24 Elo). Settling a 20-Elo difference with 80% power would
    take about 120 seeds.
  - The result is for B at 300M steps only.
  - Strength is measured against these agents. With two modes and possibly non-transitive play, another opponent
    pool could order them differently.

### Corrections

The earlier 12-seed checks compared the two builds' means with an unpaired permutation test. Both builds always
ran the same seeds, and a seed carries over between builds, so the paired test is the right one. Recomputed with
the exact sign-flip test on the per-seed differences ([paired reanalysis](logs/h2h-b48/repaired.md)):

| sweep | mean before -> after | after higher at | paired difference (95% CI, t) | p paired | p unpaired (quoted first) | r between builds |
|---|---|---|---|---|---|---|
| Phase 1-4 (cb1ab54 -> 9478414), C | 19.579 -> 19.647 | 5 of 12 | +0.068 (-0.415 to +0.551) | 0.79 | 0.82 | +0.47 |
| fe7f0ec CPU share, B | 1815 -> 1904 | 5 of 12 | +89 (-113 to +291) | 0.36 | 0.49 | +0.49 |
| fe7f0ec CPU share, C | 19.647 -> 19.473 | 6 of 12 | -0.174 (-0.552 to +0.203) | 0.33 | 0.54 | +0.64 |
| 8458d89 deferred part, A | 0.925 -> 0.925 | 2 of 7 (5 level) | -0.001 (-0.001 to 0.000) | 0.17 | 0.20 | +0.22 |
| 8458d89 deferred part, B | 1795 -> 1808 | 7 of 12 | +13 (-137 to +163) | 0.89 | 0.92 | +0.68 |
| 8458d89 deferred part, C | 19.621 -> 20.290 | 9 of 12 | +0.669 (+0.238 to +1.101) | 0.009 | 0.011 | +0.59 |
| 9670175 vectorized loss, A | 0.925 -> 0.925 | 1 of 6 (6 level) | -0.001 (-0.001 to 0.000) | 0.16 | 0.19 | +0.30 |
| 9670175 vectorized loss, B | 1695 -> 1748 | 5 of 12 | +53 (-26 to +132) | 0.098 | 0.60 | +0.89 |
| 9670175 vectorized loss, C | 20.263 -> 20.149 | 4 of 12 | -0.115 (-0.269 to +0.040) | 0.13 | 0.18 | +0.29 |
| baseline -> 9670175, A | 0.925 -> 0.925 | 7 of 8 (4 level) | +0.001 (0.000 to +0.001) | 0.047 | 0.014 | -0.36 |
| **baseline -> 9670175, B** | **1844 -> 1678** | **2 of 12** | **-166 (-303 to -29)** | **0.025** | **0.18** | **+0.77** |
| baseline -> 9670175, C | 19.579 -> 20.162 | 9 of 12 | +0.583 (+0.174 to +0.991) | 0.013 | 0.013 | +0.49 |

One reading changes: B's drop from the baseline to the final code was called not significant (p = 0.18) and is
significant paired (p = 0.025). A's p moves from 0.014 to 0.047, for a difference of 0.001 in return either way.
The others keep their reading. The 8458d89 sweep compared the deferred part with the share alone, as F against FL
does above. On 12 seeds it showed +13 Elo (95% CI -137 to +163), which cannot resolve the -69 found on 48.
