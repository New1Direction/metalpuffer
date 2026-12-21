# CPU verification of upstream Breakout on the base M4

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
  python3 bench/learning/run_one.py "$seed" "$out/baseline/$seed" --preset gpu-short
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
