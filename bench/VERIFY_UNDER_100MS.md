# CPU verification of upstream Breakout on the base M4

## Result on the M4

**Both timing targets were missed.** Verification took **279.5 ms**
at the median. Launch through the written, hashed file took **664.2 ms**.
All **30/30** compressed episode files were byte-identical to both the
original single-process evaluator and the original CPU queue. A separate
lockstep check passed on the same exports. No training, judge, clock,
held-out result or README changed.

| Interval | Original median, 10 seeds | Original worst | Selected median, 30 seeds | Selected worst |
|---|---:|---:|---:|---:|
| Launch to trainer exit | 384.755 ms | 941.673 ms | 387.953 ms | 489.412 ms |
| Exit to verified file | 482.894 ms | 822.609 ms | 279.528 ms | 741.306 ms |
| Launch to verified file | 873.661 ms | 1,764.282 ms | 664.171 ms | 1,230.718 ms |
| Internal `cpu_seconds` | 474.814 ms | 813.742 ms | 277.435 ms | 739.318 ms |

The verification median decreased **42.1%** and launch through score
decreased **24.0%** across these different seed sets. Median throughput
rose from **1.249 to 2.177 million live decisions/s per physical core**.
Median workload fell 1.6%. For a comparison holding policy and evaluation
seed fixed, the same ten baseline exports took 509.869 ms before and
297.606 ms after in uninstrumented score-only replays. Their median
within-policy saving was 201.323 ms. Those two replay series ran at
different points in the study. See the [balanced trial pairs](verification/evidence/pairs.csv)
for contemporaneous comparisons.

### Before and after by component

The table uses **mean ms and percentage of total** for those same ten
replays per path. Each column sums to the uninstrumented replay mean
before rounding. Concurrent worker breakdowns are estimates from
separate instrumented executions. The launch medians above include the
first use of each freshly built executable. They are a different sample.

| Component | Before ms | Before % | After ms | After % |
|---|---:|---:|---:|---:|
| Python setup | 0.193 | 0.04 | 0.088 | 0.03 |
| Spawn to process entry | 2.442 | 0.47 | 2.557 | 0.83 |
| Controller setup and exposed fork | 0.313 | 0.06 | 0.311 | 0.10 |
| Wait, pipe and process exit | 0.649 | 0.13 | 0.552 | 0.18 |
| Per-group argument parsing | 0.038 | 0.01 | 0.000 | 0.00 |
| Environment configuration and allocation | 7.221 | 1.40 | 0.343 | 0.11 |
| Policy load and preparation | 0.820 | 0.16 | 0.202 | 0.07 |
| Initial buffers and resets | 0.044 | 0.01 | 0.002 | 0.00 |
| Separate BF16 unpack | 36.660 | 7.12 | 0.000 | 0.00 |
| Encoder and SiLU | 128.729 | 24.99 | 94.860 | 30.95 |
| MinGRU projection | 89.319 | 17.34 | 80.604 | 26.30 |
| MinGRU gates, tanh and state update | 64.544 | 12.53 | 59.371 | 19.37 |
| Output heads | 11.197 | 2.17 | 2.223 | 0.73 |
| Other forward work | 3.959 | 0.77 | 2.173 | 0.71 |
| Scalar policy expf and tanhf | 0.000 | 0.00 | 0.000 | 0.00 |
| Sampler double exp block | 12.577 | 2.44 | 7.013 | 2.29 |
| Other sampling and logit checks | 6.095 | 1.18 | 8.777 | 2.86 |
| Environment, observations and collisions | 128.811 | 25.00 | 43.867 | 14.31 |
| Episode accounting and refill | 1.758 | 0.34 | 1.321 | 0.43 |
| Native reporting, cleanup and residual | 0.441 | 0.09 | 0.003 | 0.00 |
| Temporary CSV writes | 4.608 | 0.89 | 0.000 | 0.00 |
| Read and decode records | 5.458 | 1.06 | 0.108 | 0.04 |
| Sort rows | 0.040 | 0.01 | 0.000 | 0.00 |
| Validate and summarize | 0.375 | 0.07 | 0.394 | 0.13 |
| Temporary directory cleanup | 7.630 | 1.48 | 0.202 | 0.07 |
| Final CSV serialization | 0.427 | 0.08 | 0.482 | 0.16 |
| gzip | 0.645 | 0.13 | 0.666 | 0.22 |
| Write file | 0.128 | 0.02 | 0.229 | 0.07 |
| SHA-256 | 0.045 | 0.01 | 0.164 | 0.05 |
| **Total** | **515.167** | **100.00** | **306.511** | **100.00** |

The original reads arguments and weights for 256 groups. The new
controller parses once within the exposed launch time. Ten children
load one policy each. The median complete fork span fell from 6.10 to
3.57 ms, largely overlapping scoring. The new path includes scalar
BF16 round trips in the environment, sends rows by global ID through
shared memory and a pipe, and never writes intermediate CSVs. The
original final CSV, compression, write and hash still run. The sampler
exp block includes subtractions and summation. The floor below measures
scalar function throughput separately.

**Failures retained.** Seed 266001 was the slowest confirmation.
No confirmation met either target. Seed 266002 scored 670.96 with all three
scorers. Trials 7, 10, 12 and 14 failed the timing rule. Trial 13
produced no file in 41 cases because macOS denied a QoS request. It
failed before any paired launch. Two diagnostic builds needed corrections
before use. No benchmark attempt was retried or removed. A separate
first-use CLI check took 7.616 s through score. One existing integration
test failed on a low-space volume before passing on temporary storage.
See [test outcomes](#test-outcomes) for both limitations.

### Run the selected scorer

From the repository root on Apple Silicon with the system toolchain and
Python 3.15.3 for the recorded gzip implementation, use new directories.
The fast path is opt-in. `--legacy` selects the original queue.
`--crosscheck` compares bytes against both original paths after timing.

```bash
make -j4 metalpuffer
bash bench/head_to_head/build_eval.sh
bash bench/learning/build_queue.sh
bash bench/verification/build.sh
out=$(mktemp -d "${TMPDIR:-/tmp}/verify.XXXXXXXX")
python3 bench/verification/run.py 42 "$out/example" --crosscheck
python3 bench/verification/audit.py --check
```

The audit reads the recorded evidence without training or running
Metal. A successful evidence audit prints both missed targets. For the
full protocol see [reproduction and artifacts](#reproduction-and-artifacts).

### Empirical floor and rule changes

The ten baseline policies require a median **6,083,662.5 decisions**.
A 100 ms budget on ten cores allows **164.38 ns per decision per core**,
including overhead. In a separate low-overhead probe we timed each
worker's entire decision loop at its boundaries. All ten replays and
all ten math probes matched the original gzip bytes. The fastest of
100 workers was worker 4 (zero-based) on seed 265006. These estimates
assume all ten cores match that single best rate.

| Denominator and clock | Best ns | Median load × ns / 10 |
|---|---:|---:|
| Live decisions, wall clock | 381.161 | 231.886 ms |
| Live decisions, thread CPU clock | 343.468 | 208.954 ms |
| All SIMD slots, thread CPU clock | 339.953 | 206.816 ms |

The last row divides by even the padded lanes, then charges only the
live workload. It also removes preemption, startup, drain imbalance
and final I/O. **206.816 ms exceeds the stop threshold even on those
assumptions.** Adding the profiled 6.302 ms of work outside the loop
gives 213.118 ms. This is an empirical floor for the measured kernels
and scheduler. A different exact algorithm may change it. The actual
machine has four performance and six efficiency cores.

| Scalar call | Calls in ten probes | Samples | Best ns/call | Median ns/call | Estimated ms at median rate |
|---|---:|---:|---:|---:|---:|
| Sampler exp, double | 181,239,282 | 356,214 | 1.976 | 2.359 | 4.306 |
| Environment sinf | 2,540,233 | 317,574 | 1.415 | 1.598 | 0.041 |
| Environment cosf | 2,540,233 | 317,574 | 1.693 | 1.820 | 0.047 |
| Policy scalar tanhf and expf | 0 | 0 | — | — | 0 |

These are source-level invocations, including padded environment
lanes. The probe sampled one full exp triplet per 509 draws and one
in eight trig arguments. It replayed them in batches, subtracted a
copy control and checked the result bits. Scalar throughput on the
median load accounts for roughly **4.39 ms** of the estimate. Giving
that work zero cost leaves about **202.4 ms**. This subtraction is
illustrative because the functions overlap surrounding instructions.
The policy still uses the original NEON exp polynomial, sigmoid and
tanh. None of the gates was approximated or replaced.

Both scenarios below are unmeasured counterfactuals.

* Fewer games would change the judge. With the observed 279.528 ms
  median, 6.302 ms outside the loop and linear scaling at fixed
  decisions per game and parallel utilization, 512 games would take
  about 142.9 ms and 256 about 74.6 ms. Around 351 games would fit
  100 ms under that model. Shorter queues could have worse utilization.
  Even the optimistic loop floor gives 103.4 ms for 512 games.
* Moving the CPU audit off the clock would remove the current median
  279.5 ms verification interval and add the unmeasured GPU scorer and
  output costs. A 388.0 ms median trainer exit leaves about 112.0 ms to
  fit within 500 ms. An off-clock audit would leave that time unverified
  by the CPU. No GPU timing or speedup was measured.

### All 30 confirmation attempts

One attempt per seed, in the displayed order. All times in seconds.
The first launch stayed in the sample. The build had just been
relinked. There was no cache flush or preparatory scoring invocation
of this output path. Each of the 30,720 games used the upstream raw
score, including 45 capped games. Total live decisions were 180,937,937.
The slowest launch and verification occurred on the same first seed.

| Seed | To exit | Verification | To score | cpu_seconds | Decisions | Mean raw | Capped |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 266001 | 0.489412 | 0.741306 | 1.230718 | 0.739318 | 6045447 | 855.0557 | 3 |
| 266002 | 0.406066 | 0.255385 | 0.661451 | 0.253274 | 5315817 | 670.9639 | 0 |
| 266003 | 0.400068 | 0.313038 | 0.713106 | 0.311139 | 6219720 | 863.5518 | 0 |
| 266004 | 0.389778 | 0.234963 | 0.624741 | 0.233333 | 5459294 | 864.0000 | 0 |
| 266005 | 0.377009 | 0.245672 | 0.622681 | 0.243719 | 5893480 | 853.2793 | 1 |
| 266006 | 0.370556 | 0.289899 | 0.660456 | 0.287892 | 6700491 | 862.2578 | 0 |
| 266007 | 0.378559 | 0.247987 | 0.626546 | 0.246414 | 5609263 | 863.8076 | 1 |
| 266008 | 0.393219 | 0.282907 | 0.676126 | 0.280864 | 6019405 | 855.8232 | 1 |
| 266009 | 0.379511 | 0.283872 | 0.663383 | 0.282323 | 5916307 | 863.9785 | 0 |
| 266010 | 0.373572 | 0.265893 | 0.639466 | 0.264164 | 6143230 | 860.6562 | 3 |
| 266011 | 0.396859 | 0.309813 | 0.706672 | 0.308022 | 6416032 | 863.9043 | 2 |
| 266012 | 0.382402 | 0.257443 | 0.639845 | 0.255600 | 6142780 | 862.2041 | 0 |
| 266013 | 0.382058 | 0.244040 | 0.626098 | 0.242108 | 5864561 | 864.0000 | 0 |
| 266014 | 0.377340 | 0.264194 | 0.641533 | 0.262486 | 6379233 | 846.7314 | 1 |
| 266015 | 0.379959 | 0.249489 | 0.629448 | 0.247692 | 5957588 | 819.6143 | 0 |
| 266016 | 0.381005 | 0.269168 | 0.650172 | 0.267236 | 5823775 | 863.2656 | 2 |
| 266017 | 0.389769 | 0.323049 | 0.712818 | 0.321079 | 6416664 | 858.5889 | 4 |
| 266018 | 0.395884 | 0.279684 | 0.675567 | 0.277519 | 6111745 | 862.6504 | 2 |
| 266019 | 0.379559 | 0.311141 | 0.690700 | 0.309499 | 5896432 | 863.7402 | 0 |
| 266020 | 0.388569 | 0.333141 | 0.721711 | 0.331270 | 6250135 | 864.0000 | 0 |
| 266021 | 0.392276 | 0.264393 | 0.656669 | 0.262834 | 5734707 | 863.5166 | 1 |
| 266022 | 0.391281 | 0.294370 | 0.685651 | 0.292504 | 5860849 | 828.5176 | 0 |
| 266023 | 0.397990 | 0.311805 | 0.709795 | 0.301474 | 5786753 | 768.8672 | 1 |
| 266024 | 0.385419 | 0.348340 | 0.733759 | 0.346710 | 5812110 | 860.9102 | 1 |
| 266025 | 0.395088 | 0.269872 | 0.664959 | 0.268303 | 6295086 | 850.3623 | 5 |
| 266026 | 0.387336 | 0.279373 | 0.666709 | 0.277351 | 6394372 | 819.4668 | 12 |
| 266027 | 0.383908 | 0.248865 | 0.632773 | 0.246945 | 5863339 | 854.8809 | 2 |
| 266028 | 0.385443 | 0.257153 | 0.642597 | 0.255563 | 5881311 | 862.3896 | 1 |
| 266029 | 0.388730 | 0.294784 | 0.683513 | 0.292991 | 6089973 | 863.3330 | 0 |
| 266030 | 0.391614 | 0.285518 | 0.677131 | 0.283563 | 6638038 | 858.9072 | 2 |

## Baseline before implementation

Source `b97b089bbee59b11b5aac650b93e522a0a3711f9`. Apple M4 with 4
performance and 6 efficiency cores, 16 GiB, macOS 26.5.1 (25F80), AC
power, Apple Clang 21.0.0 and Python 3.15.3. No OS cache flush or
pre-run. The first invocation after the build stays in the sample.
One attempt per seed. The fixed `gpu-short` recipe used 2,818,048
training decisions. The evaluator used all 1,024 games and the
original decision cap, including all truncated games.

```bash
make -j4 metalpuffer
bash bench/head_to_head/build_eval.sh
bash bench/learning/build_queue.sh
out=$(mktemp -d "${TMPDIR:-/tmp}/verify.XXXXXXXX")
mkdir "$out/baseline"
for seed in {265001..265010}; do
  caffeinate -ims python3 bench/learning/run_one.py "$seed" "$out/baseline/$seed" --preset gpu-short
done
```

All times below are seconds. **Verification** is the difference
between the final two monotonic ticks of `run_one.py`. It includes
writing and hashing `episodes.csv.gz`. The evaluator's `cpu_seconds`
is an internal wall interval ending earlier. The launch clock begins
immediately before spawning the trainer and includes saving weights
and trainer exit. Neither clock stops for setup or output inside it.

| Seed | Launch to exit | Launch to score | Verification | cpu_seconds | Decisions | Mean raw | Capped |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 265001 | 0.941673 | 1.764282 | 0.822609 | 0.813742 | 6096245 | 844.8936 | 4 |
| 265002 | 0.381183 | 0.864895 | 0.483713 | 0.475541 | 5913196 | 858.7207 | 2 |
| 265003 | 0.384274 | 0.857146 | 0.472872 | 0.464182 | 5980210 | 863.2490 | 2 |
| 265004 | 0.382573 | 0.889410 | 0.506836 | 0.498611 | 6230837 | 862.0850 | 2 |
| 265005 | 0.390048 | 0.881301 | 0.491253 | 0.482634 | 6157864 | 863.3984 | 1 |
| 265006 | 0.383245 | 0.830946 | 0.447701 | 0.438675 | 5808899 | 864.0000 | 0 |
| 265007 | 0.377478 | 0.846544 | 0.469066 | 0.460197 | 5835785 | 862.1260 | 2 |
| 265008 | 0.385468 | 0.880154 | 0.494686 | 0.485613 | 6141132 | 863.3838 | 3 |
| 265009 | 0.385237 | 0.867168 | 0.481931 | 0.473046 | 6071080 | 860.1543 | 1 |
| 265010 | 0.399467 | 0.881542 | 0.482075 | 0.474087 | 6177846 | 862.1484 | 1 |
| **Median** | 0.384755 | 0.873661 | 0.482894 | 0.474814 | 6083662.5 | 862.1372 | 2.0 |
| **Maximum** | 0.941673 | 1.764282 | 0.822609 | 0.813742 | 6230837.0 | 864.0000 | 4.0 |

Median throughput divided by 10 physical cores was **1.249 M live
decisions/s per core**, including output. At the median game length,
100 ms allows 164.38 ns of aggregate core time per decision if all
ten cores stay occupied. Required throughput is 60.84 M decisions/s.

### Where verification time went

Ten score-only replays of those policies alternated the existing queue
and a temporary instrumented copy. Each produced the original compressed
episode bytes. The uninstrumented replay mean was 515.167 ms (median
509.869). The ten training launches above averaged 515.274 ms for the
same interval. The table allocates the uninstrumented **mean** wall
time so that costs add up. These are estimates for overlapping workers.

| Component | ms | % |
|---|---:|---:|
| Python preparation | 0.193 | 0.04 |
| Spawn through queue entry | 2.442 | 0.47 |
| Fork through first worker, exposed | 0.313 | 0.06 |
| Wait and exit after final worker | 0.649 | 0.13 |
| Argument parse, 256 groups | 0.038 | 0.01 |
| Environment configuration and allocation | 7.221 | 1.40 |
| Policy loading, 256 groups | 0.820 | 0.16 |
| Reset and buffers | 0.044 | 0.01 |
| BF16 observation unpacking | 36.660 | 7.12 |
| Encoder and SiLU | 128.729 | 24.99 |
| MinGRU projection | 89.319 | 17.34 |
| MinGRU NEON gates, tanh and state update | 64.544 | 12.53 |
| Heads and deterministic decode | 11.197 | 2.17 |
| Remaining forward | 3.959 | 0.77 |
| Scalar libm tanhf / expf in policy | 0 | 0 |
| Sampler double exp block, including differences and sum | 12.577 | 2.44 |
| Other sampling and logit checks | 6.095 | 1.18 |
| Reference environment step, including observations and collisions | 128.811 | 25.00 |
| Episode accounting | 1.758 | 0.34 |
| Report, free and other worker time | 0.441 | 0.09 |
| Temporary CSV writes | 4.608 | 0.89 |
| Python CSV read, parse, validate | 5.458 | 1.06 |
| Python sort | 0.040 | 0.01 |
| Python summary | 0.375 | 0.07 |
| Temporary directory cleanup | 7.630 | 1.48 |
| Python CSV encode | 0.428 | 0.08 |
| gzip | 0.645 | 0.13 |
| Final file write | 0.128 | 0.02 |
| SHA-256 | 0.045 | 0.01 |

The queue launches ten children. The median fork span was 6.10 ms,
mostly overlapping useful work. Spawn includes an estimated 1.28 ms
from return of Popen to entry based on the median probe. Within
the worker interval, we weight elapsed phase times across workers,
subtract estimated clock overhead and scale to the observed native wall
interval. The median clock cost was 7.53 ns. We sampled one in 64
three-call softmax blocks. This is an inclusive estimate of the exp
loop. The 32-wide policy uses the existing NEON polynomial for its
activations. It made no scalar tanhf or expf calls. The sampler used
three scalar double exp calls per live decision. Trigonometry in
collisions remains in the environment row.

The four-lane schedule performed a median 7,305,750 policy and
environment lane steps for 6,083,662.5 live decisions. The original
keeps stepping all four lanes to the last completion in each group.
Only live decisions enter the reported throughput.

The first disposable probe generator stopped on an ambiguous source
marker before compilation. Qualifying it by indentation resolved the
ambiguity. No measured run failed or was repeated.

## Trial rules

Freeze the baseline before implementation. For each trial, predict one
change, benchmark it against the last accepted method on ten new paired
training seeds, and use each seed once per arm. Randomize order with
five first positions per arm. No workers start before the launch clock.
The primary comparison is verification in ms. Require a lower median,
positive median paired saving exceeding the estimated noise of that
median (1.4826 × MAD × 1.2533 / sqrt(10)), and byte identity on the
fixed corpus and every timed pair. Report uncertainty separately.
Parallel startup must also avoid a higher median trainer-exit time.
All measured launches remain in the records, including any failures.

The corpus includes all ten baseline exports, uniform and fresh short
training runs with smaller budgets used for coverage only. The original
unsplit C evaluator supplies a separately computed reference for each
policy, with identical CSV serialization and gzip settings. The 30 seeds
266001–266030 remain sealed until the last choice. Each final crosscheck
runs after the candidate file and its final timing tick. It never
contributes work to the candidate. No previous policy or episode data
may enter a production score.

## Search log

The corpus has 41 references from the unmodified single-process
`breakout_eval`: 265001–265010, six seeds apiece at 1, 8, 40, 100 and
140 rollouts (265011–265040), and uniform at evaluation seed 7265041.
It covers 41,984 games, 144,455,707 decisions, 154 to 36,000 decisions
per game and 39 truncations. Each scored pair uses 10 new seeds starting
at 8,100,001 + 10 × (trial number − 1). The same seed in the two arms
must give identical exported policies and episode files.

1. Direct CPU dispatch. The reference emulates a 256-thread block for
   four environments, only 32 lanes doing work. Invoke the same upstream
   frame and cooperative observation functions on live slots. Keep the
   scoring loop and policy intact. Expect 25–50 ms from the 129 ms
   environment cost.

   Kept. All 41 files matched. Verification median
   499.225 → 461.590 ms. Paired saving 37.682 ms, noise
   5.609 ms, 10/10 faster. Launch to score 878.275 → 860.674 ms.

2. Pack the 108 binary brick flags into BF16 with NEON while keeping
   the upstream eight scalar slots and two unwritten slots intact.
   Expect 25–45 ms by replacing the per-flag loop in the environment cost.

   Kept. All 41 files matched. Verification median
   447.396 → 413.284 ms. Paired saving 37.067 ms, noise
   1.854 ms, 10/10 faster. Launch to score 848.106 → 793.138 ms.

3. Replace the group CSV/JSON communication with 1,024 fixed-size
   records in shared memory and one ordered binary response. Keep
   four-lane groups, the atomic queue and per-group policy/environment
   creation. The new controller takes fixed dimensions directly. The
   baseline spent 17.7 ms writing, parsing and unlinking files. Expect
   10–18 ms after accounting for transport.

   Kept. All 41 files matched. Verification median
   415.788 → 395.245 ms. Paired saving 20.020 ms, noise
   4.199 ms, 7/10 faster. Launch to score 807.578 → 786.290 ms.
   This includes the fixed-size controller handling the result buffer.
   The measurement cannot isolate filesystem time alone.

4. Move per-group setup and teardown to worker lifetime, calling the
   same reset and explicitly clearing episode logs. No schedule change.
   Expect 6–8 ms from configuration, policy parsing and allocation.

   Kept. All 41 files matched. Verification median
   410.965 → 399.970 ms. Paired saving 5.320 ms, noise
   4.814 ms, 7/10 faster. Launch to score 805.533 → 789.828 ms.
   Narrow pass by the preset rule. One slow candidate took 634.768 ms.

5. Refill a finished lane immediately with the next independent game.
   Keep each global ID's keyed action draws and reset recurrent state
   on its first decision. Eliminating most of the 20% surplus lane work
   should save 45–60 ms, allowing for worker tails.

   Kept. All 41 files matched. Verification median
   406.263 → 346.207 ms. Paired saving 56.999 ms, noise
   10.303 ms, 10/10 faster. Launch to score 798.844 → 744.430 ms.

6. Keep evaluator-ready observations. Round the eight scalar fields
   through upstream BF16 as before, widen only these and refresh the
   108 exact zero/one floats only on a changed mask or reset. Predict
   20–35 ms from unpack and binary feature work.

   Kept. All 41 files matched. Verification median
   361.832 → 304.351 ms. Paired saving 48.309 ms, noise
   8.886 ms, 10/10 faster. Launch to score 757.596 → 709.080 ms.
   The paired gain exceeded the prediction. All 41 gzips matched.

**Reprofile at 85d3637.** The same ten replay policies took 317.157
ms mean (309.762 median), with a median 6,192,050 executed slots.
Encoder, projection, recurrent gates and heads/dispatch accounted for
110.426, 74.748, 54.921 and 12.922 ms. Environment plus unpack was
40.563 ms. The sampler's exponential block took an estimated 11.288 ms.
Effective aggregate cost was 514 ns per decision per worker, best single
worker 418 ns. No new model was trained during profiling.

7. Specialize the existing NEON policy calls for a plain, single-layer
   32-wide MinGRU and its three logits. Reuse the runtime formulas,
   omitting the unused critic and deterministic decode. Expect 5–15 ms
   from fixed dimensions, fewer copies and the smaller head.

   Reverted. All 41 files matched. Verification median
   342.588 → 346.785 ms. Paired saving 13.416 ms, noise
   11.474 ms, 6/10 faster. Launch to score 733.111 → 753.438 ms.
   The candidate median increased despite a positive paired estimate.

8. Use a sparse encoder for the study shape. Visit only destroyed
   brick columns, adding their transposed weights in the same residue
   class and order as the runtime FMA chain, with its pairwise reduction
   and tail. Keep the existing activation code. The old logit wrapper
   has no sparse entry, so dispatch through the plain runtime for this
   shape. Expect 20–40 ms from the 110 ms encoder.

   Kept. All 41 files matched. Verification median
   316.271 → 305.888 ms. Paired saving 13.551 ms, noise
   11.281 ms, 6/10 faster. Launch to score 704.895 → 703.845 ms.
   Narrow pass. A separate build compared every post-SiLU encoder
   vector against the stock four-lane function on the full study corpus
   and reproduced all 41 files. The first attempt to compile this
   diagnostic had a misquoted shell expansion. Corrected before use.

9. Cache each of the first two dot product chains in a slot. The
   paddle height and vertical velocity change infrequently. Compare
   the full brick mask and the two FP32 inputs bitwise before reuse.
   The ball position chains still run each step. Expect 12–22 ms
   saved if roughly a third of the sparse adds can be removed.

   Kept. All 41 files matched. Verification median
   311.958 → 293.197 ms. Paired saving 25.549 ms, noise
   7.379 ms, 8/10 faster. Launch to score 716.294 → 702.378 ms.
   The separate all-step encoder check also passed the corpus.

10. Project sixteen agents together with the M4 CPU's FP32 SME
    instructions. Assign one ZA tile per k mod 4 and preserve the
    runtime reduction and bias order. The 16-row tile needs larger
    batches. Predict a net saving of 10–25 ms from the ~75 ms
    projection, after allowing for extra tail work and the streaming
    mode switch. No activation change.

   Reverted. All 41 files matched. Verification median
   316.160 → 429.867 ms. Paired saving -115.407 ms, noise
   15.873 ms, 0/10 faster. Launch to score 723.018 → 827.650 ms.
   Larger batches with separate streaming calls were slower for all pairs.
   A second build checked encoder and projection vectors at every step,
   as well as the gzip bytes, on the corpus. All matched.

### Reprofile after trial 9

Ten clean replays and ten probes produced identical bytes. Mean clean
time was 326.831 ms. Encoder and SiLU were 93.635 ms, projection
97.572 ms, recurrent gates 59.912 ms, head 2.521 ms and other forward
work 2.611 ms. Environment and observations were 46.085 ms, sampling
16.115 ms including 7.227 ms in the double exp block. The compiler
fully unrolled the projection inner loop. The 128 vector FMA block
contains over 100 stack-referencing instructions in this build.

11. Limit the projection inner loop to one four-term step per
    iteration. Keep the original weight layout, order and horizontal
    reductions while avoiding register spills. Expect 15–25 ms from
    the 98 ms projection.

   Kept. All 41 files matched. Verification median
   311.108 → 286.883 ms. Paired saving 24.349 ms, noise
   13.871 ms, 8/10 faster. Launch to score 727.432 → 702.917 ms.
   The diagnostic matched encoder and projection bits for the full
   corpus. The projection loop has no stack accesses in this build.

An additional untimed build with `--check-bits` compared every step
after trial 11. It checks the encoder, MinGRU projection, recurrent
state and logits of the optimized network against the stock runtime.
For every policy, the full upstream launch checks all simulation fields,
the log, terminal and reward bits, and all 118 observation slots after
each step. Separate buffers check resets. All 41 files matched,
including the capped and short episodes. The regular scorer does not
consult the oracle.

12. Prove collision-free motion for open space between the bottom
    of the bricks and the top of the paddle. Compute each of the three
    FP32 additions and paddle clamps in order, with the upstream code
    for every other case. Expect to save 6–12 ms of the environment's
    46 ms.

   Reverted. All 41 files matched. Verification median
   298.885 → 276.279 ms. Paired saving 11.441 ms, noise
   13.177 ms, 7/10 faster. Launch to score 698.772 → 669.520 ms.
   Full lockstep check passed as well. The median paired gain
   missed the noise cutoff, so discard the fast flight code.

13. Request user-initiated QoS for each child process after fork.
    The tail and heterogeneous core rates suggest that earlier
    scheduling on available performance cores might save 5–10 ms.
    No change to the trainer process or to system settings.

   Rejected at the identity check. 41 cases failed.
   All 41 returned incomplete output. An isolated fork probe
   reproduced EPERM on the QoS call in 10/10 children. No file
   passed, so this arm never qualified for training pairs. No retries.

14. Specialize the four sparse feature chains at compile time. The
    two position chains never use a cached sum, so explicitly
    unrolling the outer loop can remove their cache branches and
    temporary copies. Expect 5–12 ms out of ~94 ms.

   Reverted. All 41 files matched. Verification median
   286.066 → 309.434 ms. Paired saving -11.937 ms, noise
   6.412 ms, 3/10 faster. Launch to score 702.844 → 696.300 ms.
   The larger function was slower. With three rejections,
   pause tuning and measure the current path at finer resolution.

### Stop rule and locked selection

Trial 11 is the last accepted version. Ten minimal-instrumentation
replays and ten scalar-call probes produced the original 20/20 files.
The best measured thread CPU cost was 343.468 ns per live decision.
Even charging just 339.953 ns per lane, with ten copies of that fastest
core, no idle lanes, and free setup and I/O, the baseline median load
takes 206.816 ms. This exceeds the 100 ms stop condition for this path.
Stop tuning. Confirm the selected build once on 266001–266030 in order.
The default release binary matches trial 11 byte for byte
(`48191d726fe04ff49184e9668b45f93fd6b12b48fdb32e1211ca9c93c1b94153`).
Use the original evaluator and old queue only after all timed runs.

## Reproduction and artifacts

The opt-in [launcher](verification/run.py) calls the original
`run_one.run` with `gpu-short`. Its context changes only the
`queue_eval.scheduled` callback, then restores it. The trainer exits
before the scorer starts. Training always starts from scratch. Both
routes call the same `evaluate.score` to summarize, serialize, compress,
write and hash. The fast worker includes the pinned reference translation
unit, preserves its FP contraction flag and uses the same frame function,
reset, BF16 scalar rounding, splitmix draws and double-precision inverse
CDF. There are eight cooperative lanes upstream. Scalar slots 8 and 9
stay zero, and the 108 brick flags start at index 10.

The 32-wide one-layer MinGRU uses four-lane FP32 NEON. The sparse
encoder stores transposed weights. Each of four partial sums visits the
same nonzero feature indices in the same order as the original. The
reduction is `(p0 + p1) + (p2 + p3)` before the bias and two tail
terms. Two exact partial sums can be reused only on matching input
and mask bits. A worker owns its environment and network. An atomic
index assigns each game once. Reusing a slot resets all state and its
first-step flag. ID and decision index determine the draws regardless
of worker order. No previous game's policy result or archived episode
is used to score a new export. Other policy shapes use the original
forward routine. This path was tested on the fixed study protocol.

### Fresh confirmation

Use a fresh build and output path for this sequence. Skip the example
above if measuring first use. The clocks run only in the `time` phase.
The two audit phases use the saved exports. `crosscheck` calls
`run.py --existing --crosscheck` for every seed. `diagnose` also checks
activation, recurrent and environment bits using an instrumented build.
The controller reserves each phase exclusively, including on failure.

```bash
make -j4 metalpuffer
bash bench/head_to_head/build_eval.sh
bash bench/learning/build_queue.sh
bash bench/verification/build.sh
out=$(mktemp -d "${TMPDIR:-/tmp}/verify.XXXXXXXX")
v=bench/verification
caffeinate -ims python3 "$v/confirm.py" time "$out/confirm"
caffeinate -ims python3 "$v/confirm.py" crosscheck "$out/confirm"
bash "$v/build.sh" "$out/tbits/build" --check-bits
caffeinate -ims python3 "$v/confirm.py" diagnose "$out/confirm" \
    --probe "$out/tbits/build/verify"
```

### Corpus and profiles

First run the unmodified baseline loop above, using its `out` for
this section. `weak` changes only the rollout count for the thirty
extra test fixtures. There is no change to the measured recipe. The
`references` command always calls the unmodified, unsplit CPU binary.
The probe generator writes disposable copies below the output path.

```bash
v=bench/verification
caffeinate -ims python3 "$v/oracle.py" weak "$out/baseline"
caffeinate -ims python3 "$v/oracle.py" references "$out/baseline"
bash "$v/build.sh" "$out/t11/build"
bash "$v/build.sh" "$out/tbits/build" --check-bits
caffeinate -ims python3 - "$out" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, 'bench/verification')
from trial import check_corpus
work = Path(sys.argv[1]).resolve()
for number in (11, 'bits'):
    if check_corpus(work, number, work / f't{number}/corpus'):
        raise SystemExit('identity failure')
PY
python3 "$v/profile/build_profile.py" "$out/probe0"
caffeinate -ims python3 "$v/profile/profile_queue.py" \
    "$out/baseline" "$out/probe0/probe" "$out/profile0"
python3 "$v/profile/profile_queue.py" --summary "$out/profile0"
fast="$out/t11/build/verify"
python3 "$v/profile/profile_worker.py" "$out/probe11" --build "$fast"
caffeinate -ims python3 "$v/profile/profile_worker.py" "$out/probe11" \
    --measure "$fast" --baseline "$out/baseline"
python3 "$v/profile/floor.py" "$out/floor" --build "$fast"
caffeinate -ims python3 "$v/profile/floor.py" "$out/floor" --measure "$out/baseline"
```

### Evidence and trials

* [Every launch](verification/evidence/launches.csv) lists actual clocks,
  decisions, raw scores and file hashes. [Training pairs](verification/evidence/pairs.csv)
  lists all 260 timed arms in order. Arm a is the last accepted method.
  Arm b is the candidate. [Corpus](verification/evidence/corpus.csv)
  records all 41 outcomes per candidate, including the 41 failures in
  trial 13. [Components](verification/evidence/components.csv) and
  [floor inputs and results](verification/evidence/floor.json) retain
  precision beyond the rounded figures above.
* [Raw measurements](verification/evidence/measurements.json.gz) contains
  the run plans, timestamps, commands, profile samples, process reports,
  digests, trial decisions, rejected patches and errors. Absolute local
  prefixes are replaced with `$REPO`, `$WORK` and `$HOME`. The
  [manifest](verification/evidence/manifest.json) pins the data and
  frozen sources. [Game files](verification/evidence/games.zip) contains
  all 431 compressed outputs for the baseline, oracle, timed pairs and
  confirmation, including independent crosschecks. Repeated untimed
  corpus and profile copies are represented by digest. Policy exports
  and per-iteration training logs remain local and are unnecessary for
  the offline audit.
* To reconstruct a trial, build the selected historical revisions
  with `bash bench/verification/build.sh "$out/tN/build"` in separate
  checkouts, replacing N by the numerical trial. The accepted revisions
  in order are 1 `ff4b8da`, 2 `4cc75c4`, 3 `9567720`, 4 `b30a79d`,
  5 `d62f6f1`, 6 `85d3637`, 8 `b647965`, 9 `7ccd681`, 11 `d0f563a`.
  For the discarded versions apply the recorded `tN/candidate.diff` to
  the parent of the corresponding rejection commit. Use a clean
  corpus directory for each comparison. The trial controller reserves
  a run before testing eligibility and only launches pairs on success.
  Example after building 9 and 11 with a fresh corpus and no
  `t11/corpus` yet, run
  `caffeinate -ims python3 bench/verification/trial.py "$out" 11 9`.
  The final confirmation was frozen in `def8455`.

### Test commands

Run the integration checks from a clean checkout. Use a new destination
for the existing M4 release suite. The historical Metal integration test
enforces at least 2 GiB free on its output filesystem, checked once a
second. Leave room for build products as well. Inspect that volume first.

```bash
df -h bench/cross-platform
bash bench/head_to_head/tests/check_repository.sh
checks=$(mktemp -d "${TMPDIR:-/tmp}/verify-checks.XXXXXXXX")
bash bench/learning/check_m4.sh "$checks/release"
python3 bench/verification/test_verification.py
python3 bench/verification/audit.py --check
git diff --check
```

### Test outcomes

The [test logs](verification/evidence/validation.json.gz) record a
clean local checkout of `dea8118` with the same release and diagnostic
binary SHA-256 values as the selected builds. The first repository
suite exited 1. Its only failing spec was
`bench/cross-platform/tests/test_run_metal.py`. Three assertions on
the single `RunMetalTest` job saw SIGKILL, an incomplete JSON line and
three of four checkpoints. The **300 s timeout** did not fire. The
class cleaned up its job record, so the original kill reason was
unavailable. We separately reproduced the runner's active storage guard
on that volume at 1,060,732,928 free bytes against its 2,147,483,648
minimum. No benchmark attempt ran through this test runner.

We corrected the storage condition without changing the test or guard.
A direct tmpfs mount was denied. A temporary RAM-backed volume was
formatted as APFS for subsecond checkpoint timestamps and mounted
over the clean checkout's empty `bench/cross-platform/runs` directory.
The unmodified guard accepted 2,405,888,000 free bytes. Only the
affected class ran again. All six cases passed in 4.410 s. The volume
was detached. This was a targeted pass following an environment fix.
The full repository suite was not repeated.

```bash
python3 bench/cross-platform/tests/test_run_metal.py -v RunMetalTest
```

The other repository checks passed, including the 28 gradient checks,
environment checks, 33 algorithm checks and historical evidence
verification. The suite reported skipped layer kernels in the fused
rollout check and skipped the glibc-specific system `rand_r` comparison
on macOS. The M4 release suite passed, including CPU comparisons and
the Metal replay gate. All ten new verification tests and the data
audit passed.

The following **integration checks** occurred after the
sealed experiment. Their original launch clocks are retained. They
used different seeds and fresh process paths in the test checkout.
They do not estimate a paired speedup. The long first use of the
new CLI means the study cannot guarantee low cold-start latency.

| Smoke check | Seed | Exit s | Verification s | To score s | Outcome |
|---|---:|---:|---:|---:|---|
| Existing M4 release | 42 | 0.517165 | 2.705576 | 3.222741 | Queue, four-worker and unsplit agree |
| Selected CLI | 43 | 0.378064 | 7.237455 | 7.615519 | Both byte comparisons agree |
| Legacy CLI | 44 | 0.391902 | 0.616350 | 1.008252 | Completed |

```bash
python3 bench/verification/run.py 43 "$checks/fast" --crosscheck
python3 bench/verification/run.py 44 "$checks/legacy" --legacy
```
