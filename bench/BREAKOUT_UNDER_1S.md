# Mini Breakout (built-in) in under one second

Mini Breakout is our own small game with 37 inputs and 32 bricks. It is not
PufferLib's Breakout, so these times can't be compared with
[that study](learning/README.md).

**All ten cold runs finished with a return above 20 in under 0.90 s.**
The median time was **0.88085 s** and the slowest was **0.8945 s**.
The minimum final return was **20.201**. All ten warm runs also passed.
Neither series had any NaNs. Times use the original training clock.

[Reproduce](#reproduction) · [Per-seed results](#confirmation-runs) ·
[Controls](#regression-controls) · [Checks](#correctness-checks) ·
[Baseline](#baseline-on-this-m4) · [Profiles](#where-the-time-went) ·
[Experiments](#experiment-log) · [All 86 blocks](#trial-results)

| Run | Seeds | Steps | Median s | Worst s | M SPS | Median final | Min final | ≥20 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original C, warm | 42–51 | 240,123,904 | 4.78650 | 5.0731 | 50.17 | 20.3680 | 19.896 | 9/10 |
| Original C, cold | 42–51 | 240,123,904 | 4.97095 | 5.1234 | 48.31 | 20.3195 | 19.998 | 9/10 |
| Selected settings, development | 42–51 | 44,052,480 | 0.88045 | 0.8995 | 50.03 | 20.4025 | 20.178 | 10/10 |
| Confirmation, cold | 19042–19051 | 44,052,480 | 0.88085 | 0.8945 | 50.01 | 20.5715 | 20.201 | 10/10 |
| Confirmation, warm | 19042–19051 | 44,052,480 | 0.90535 | 0.9297 | 48.66 | 20.5475 | 20.225 | 10/10 |

Against the published 4.89 s at 49.06M SPS, this is **5.55× faster**.
Training uses 81.7% fewer steps and cold throughput rose 1.9%. The result
uses the existing FlashPPO implementation with different training parameters
and a fixed CPU share.
The environment, initialization method, trainer, score, clock, step accounting,
and shared benchmark configurations are unchanged.

For the cold runs the median first hit was at 25.99M steps
(0.5161 s). The median sustained crossing was 34.42M
(0.6883 s). Training continued to the fixed budget in all runs.
The timing estimate is 0.249 ms of excess first-iteration cost plus
44.052M steps at 50.032M steady SPS.
Observed median cold wall time including launch and exit was 0.93672 s.
The README measures final training return over the latest 512 completed
episodes. It has no separate frozen-policy evaluation.

## Reproduction

Build on macOS with Low Power Mode off and no other training processes using
the GPU. From the repository root, run

```bash
make && make examples
python3 bench/breakout_1s/run.py verify
```

The command runs ten consecutive processes with the application archive
disabled, then ten more with the normal archive. Expect two lines beginning
`PASS 10/10` and an exit code of zero. `--first-seed N` uses ten
consecutive seeds starting at N. The harness writes raw stdout, JSONL, launch
times and CSV under `bench/breakout_1s/runs/`. Each process trains from
scratch. Only the training clock counts towards the target.

For one cold run from the confirmation series in a shell without other
`MP_*` overrides, use

```bash
MP_NO_PSO_CACHE=1 MP_CPU_SHARE=0.39 caffeinate -i -s ./metalpuffer --env breakout --arch mlp --layers 1 --hidden 64 --num-envs 3840 --bptt 24 --epochs 1 --minibatches 1 --total-steps 44000000 --no-tui --ent-coef 0 --lr 0.01 --gae-lambda 0.99 --gamma 0.999 --vf-coef 0.25 --max-grad-norm 0.2 --seed 19042 --log breakout.jsonl
```

For one warm run, omit `MP_NO_PSO_CACHE=1`. To reproduce any other recorded
block, replace `verify` with its trial name, such as `readme`, `cold_readme`
or `h01`. The verifier applies the same thresholds to every block, so it
will exit nonzero on the original configuration and on unsuccessful trials.
The shared `bench.sh` configuration C still runs the historical workload.

On the measurement machine, the ignored directory
`bench/breakout_1s/runs/20261220-m4/` contains all 860 original training
logs and the regression logs. The tracked CSVs are portable. To apply the
original summarizer to the four archived blocks on this Mac, run

```bash
python3 bench/summarize.py bench/breakout_1s/runs/20261220-m4/summary --md
```

It reports the cold result as 50.01M SPS and 20.572. The unrounded median
of the ten console scores is 20.5715. The first-second breakdown is empty
because the selected runs finished in less than one second.

## Measurement contract

Recorded before the first build or edit on 20 December 2026, starting at `9157826`.
This is the built-in 37-observation Breakout environment on the M4. The 118-observation
plugin and the time-to-700 study are separate workloads. The original command in
[bench.sh](bench.sh), configuration C, was

```bash
caffeinate -i -s ./metalpuffer --env breakout --arch mlp --layers 1 --hidden 64 --num-envs 8192 --bptt 32 --epochs 1 --minibatches 2 --total-steps 240000000 --no-tui --log C.jsonl
```

The default backend is GPU, the default seed is 42 and the MLP uses FP16 FlashPPO
with automatic CPU sharing. The [three archived runs](logs/phase5-final/) report
separate medians of 4.89 s, 49.06M SPS and 20.164 return. The time and SPS medians
came from run 3, the return median from run 1.

- [The trainer](../src/ppo.mm#L3136) takes a steady-clock timestamp at `t_global_start`
  after device, shader, buffer, network and environment initialization. It includes
  the first iteration, all rollouts, GAE, updates, intermediate logging and synchronization.
  Each iteration's [elapsed time](../src/ppo.mm#L3308-L3312) is sampled in `finish_iter_metrics` following the
  GPU wait and episode-stat drain. The last sample precedes final log emission, cleanup
  and process exit. This is the README clock. Nothing is moved across either boundary.
- The trainer rounds up to complete iterations. C runs 916 iterations of 262,144 steps,
  totaling 240,123,904. `Total SPS` is actual steps divided by elapsed time. Use the
  final JSONL `elapsed_s` (four decimals) and cross-check it against the ratio of
  steps to the printed integer SPS, which has higher precision. The console time
  is rounded to hundredths. Process launch through exit is a separate diagnostic.
- [summarize.py](summarize.py#L25-L39) reads the last [Finished line](../src/main.mm#L771-L776).
  `final_ep_return` is the trainer's [rolling mean](../src/ppo.mm#L3041-L3085) over the most recent 512 completed
  episodes. There is no separate frozen-policy evaluation for this row. Require
  both the printed return and the last JSONL return to reach 20, with no nonfinite
  metrics. Never substitute a peak, an earlier crossing, or a separate evaluation.
- For diagnostics, first crossing is the first iteration with `ep_return >= 20`.
  Sustained crossing is the first iteration after the last miss, provided the run
  ends at or above the bar. These describe that particular learning-rate schedule.
- Run every configuration from fresh weights. Use consecutive development seeds 42–51
  and initial confirmation seeds 1042–1051. Subsequent configurations advanced
  to the next seed block by adding 1,000. No retries or dropped runs. Require a
  median below 1.00 s and a maximum below 1.10 s on ten consecutive runs. Distinguish
  cold processes with the MetalPuffer binary archive disabled (`MP_NO_PSO_CACHE=1`)
  from normal warm-cache launches. The operating system's private driver cache
  is outside the benchmark's control.

## Confirmation runs

### Cold confirmation

| Seed | Training s | Steps | Total SPS | Final return | First step ≥20 | First s | Sustained from step | From s | Process s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 19042 | 0.8945 | 44,052,480 | 49,246,596 | 20.703 | 24,330,240 | 0.4980 | 31,887,360 | 0.6493 | 0.9493 |
| 19043 | 0.8813 | 44,052,480 | 49,986,415 | 20.695 | 24,883,200 | 0.4937 | 34,099,200 | 0.6815 | 0.9363 |
| 19044 | 0.8910 | 44,052,480 | 49,442,999 | 20.604 | 25,159,680 | 0.4998 | 28,938,240 | 0.5761 | 0.9454 |
| 19045 | 0.8834 | 44,052,480 | 49,869,321 | 20.627 | 29,491,200 | 0.5852 | 34,744,320 | 0.6951 | 0.9371 |
| 19046 | 0.8800 | 44,052,480 | 50,057,238 | 20.402 | 22,763,520 | 0.4518 | 37,877,760 | 0.7554 | 0.9334 |
| 19047 | 0.8795 | 44,052,480 | 50,090,658 | 20.336 | 26,818,560 | 0.5325 | 31,334,400 | 0.6232 | 0.9333 |
| 19048 | 0.8792 | 44,052,480 | 50,104,263 | 20.344 | 27,002,880 | 0.5365 | 39,905,280 | 0.7953 | 0.9328 |
| 19049 | 0.8804 | 44,052,480 | 50,039,358 | 20.539 | 28,293,120 | 0.5638 | 36,679,680 | 0.7321 | 0.9371 |
| 19050 | 0.8787 | 44,052,480 | 50,131,760 | 20.201 | 29,952,000 | 0.5949 | 35,205,120 | 0.7002 | 0.9337 |
| 19051 | 0.8841 | 44,052,480 | 49,826,065 | 20.621 | 23,869,440 | 0.4745 | 33,914,880 | 0.6787 | 0.9390 |

Median 0.88085 s, worst 0.8945 s, median 50.01M SPS, median final return 20.5715, minimum 20.201. Median launch to exit 0.93672 s. Zero NaNs.

### Warm confirmation

| Seed | Training s | Steps | Total SPS | Final return | First step ≥20 | First s | Sustained from step | From s | Process s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 19042 | 0.8905 | 44,052,480 | 49,468,865 | 20.529 | 27,095,040 | 0.5424 | 33,454,080 | 0.6744 | 0.9523 |
| 19043 | 0.8900 | 44,052,480 | 49,497,245 | 20.225 | 28,385,280 | 0.5693 | 43,038,720 | 0.8687 | 0.9483 |
| 19044 | 0.8983 | 44,052,480 | 49,039,597 | 20.691 | 24,145,920 | 0.4840 | 30,689,280 | 0.6189 | 0.9578 |
| 19045 | 0.8941 | 44,052,480 | 49,269,043 | 20.377 | 25,528,320 | 0.5129 | 35,665,920 | 0.7214 | 0.9584 |
| 19046 | 0.9035 | 44,052,480 | 48,757,272 | 20.801 | 23,685,120 | 0.4806 | 32,993,280 | 0.6727 | 0.9631 |
| 19047 | 0.9204 | 44,052,480 | 47,864,117 | 20.373 | 23,685,120 | 0.4985 | 31,610,880 | 0.6604 | 0.9778 |
| 19048 | 0.9297 | 44,052,480 | 47,381,844 | 20.576 | 22,763,520 | 0.4846 | 33,638,400 | 0.7111 | 0.9880 |
| 19049 | 0.9072 | 44,052,480 | 48,558,269 | 20.297 | 25,620,480 | 0.5213 | 35,665,920 | 0.7312 | 0.9656 |
| 19050 | 0.9160 | 44,052,480 | 48,091,265 | 20.637 | 29,583,360 | 0.6079 | 39,168,000 | 0.8106 | 0.9746 |
| 19051 | 0.9162 | 44,052,480 | 48,082,313 | 20.566 | 22,671,360 | 0.4650 | 29,859,840 | 0.6157 | 0.9746 |

Median 0.90535 s, worst 0.9297 s, median 48.66M SPS, median final return 20.5475, minimum 20.225. Median launch to exit 0.96436 s. Zero NaNs.

### Learning curves with the application archive disabled

At each fraction of its own budget, the table shows the median elapsed time,
median cumulative SPS, median current return and how many runs were at 20.
The ten individual trajectories are in the CSV files. Late returns can still
move below the target. Only the last row of each run decides the outcome.

| Schedule | Budget | Steps M | Seconds | M SPS | Median return | At 20 or above |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original C | 10% | 24.117 | 0.48295 | 49.94 | 2.793 | 0/10 |
| Original C | 25% | 60.031 | 1.22895 | 48.85 | 16.708 | 0/10 |
| Original C | 50% | 120.062 | 2.48715 | 48.27 | 19.854 | 2/10 |
| Original C | 75% | 180.093 | 3.72840 | 48.30 | 20.113 | 6/10 |
| Original C | 90% | 216.007 | 4.47655 | 48.25 | 20.181 | 8/10 |
| Original C | 100% | 240.124 | 4.97095 | 48.31 | 20.319 | 9/10 |
| H49 | 10% | 4.424 | 0.08605 | 51.41 | 1.565 | 0/10 |
| H49 | 25% | 11.059 | 0.21750 | 50.85 | 6.282 | 0/10 |
| H49 | 50% | 22.026 | 0.43685 | 50.42 | 18.395 | 0/10 |
| H49 | 75% | 32.993 | 0.65780 | 50.16 | 20.218 | 9/10 |
| H49 | 90% | 39.629 | 0.79175 | 50.05 | 20.579 | 9/10 |
| H49 | 100% | 44.052 | 0.88085 | 50.01 | 20.571 | 10/10 |

### Why this configuration passed

H49 keeps the original H64, single-layer MLP and trains from scratch. It
uses a rollout of 3,840 × 24, one epoch and one contiguous minibatch. That
means 92,160 steps per iteration and 478 updates in 44,052,480 actual steps.
The original C used 131,072 samples per minibatch, two updates per rollout
and 1,832 updates in 240,123,904 steps. Smaller minibatches increase the
number of updates per million steps. Most of the time saved came from the
smaller training budget. None of the work was moved outside the timer.

The learning rate starts at 0.01 with the original linear decay. Discount
is 0.999 and GAE lambda is 0.99. The entropy coefficient is zero, the value
coefficient is 0.25, the gradient norm cap is 0.2, and PPO clipping remains
at 0.2. Action sampling is unchanged. With `MP_CPU_SHARE=0.39` the GPU
still uses `flash_ppo_train_h64_fast_f16`. The CPU computes a fixed part
of the same FlashPPO minibatch with the existing one-iteration delay.
The setting applies to this command alone.

In development H49 cut H48's median time by 30.90 ms, exceeding the population
standard deviations of 6.31 ms in H48 and 6.84 ms in H49. Raising the CPU share
from 35% to 39% reduced the measured GPU update from 1.002 to 0.934 ms per
iteration. The mean GPU wait for the deferred job rose from 25.6 to 47.1 µs.
Median overall throughput improved from 48.34M to 50.03M SPS in that comparison.

Cold median throughput exceeded the published number by 1.9% and this
study's cold baseline by 3.5%. Warm throughput was 48.66M SPS, compared
with 50.17M SPS for the warm baseline. Scheduling, other GPU clients and
the order of completed episodes can affect later results on the same seed.

## Regression controls

The gate allows at most a 2% drop in median total SPS on each environment
and no decline in median final return. Duel Arena total steps include its
frozen opponent. [All raw summary values](breakout_1s/results/controls.csv)
include trained SPS, time and other GPU activity. Every run reported zero
NaNs. The following comparisons use the same trainer binary on both sides.
Its SHA-256 digest was
`0267efcd2b123c0a8091329e2b549cdc82adf142d5e776a47893b5bf3d2a6f77`.

- Through H23 the reference is `before`. Both arms used three repeats of
  the unchanged A and B configurations on seed 42.
- H24 through H42 alternate reference and candidate builds at each repetition.
  Each uses three repeats of seed 42 and has its own preceding baseline row.
- From H43 on, use **ten matched seeds** from 42 through 51, always A then B.
  Alternate the build order on successive seeds. All attempts count. Use
  the preceding baseline row, including the same ten seeds, for comparison.
- The separate `fixed` diagnostic uses three repeats on seed 42 with a fixed
  25% CPU share. Its split applies only to its two control rows.
  The default CPU share adapts to GPU and CPU timings.

| Series | Squared M SPS | Δ SPS | Final | Duel Arena M SPS | Δ SPS | Final |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| before | 68.346 | — | 0.9250 | 72.912 | — | 0.0540 |
| h08 | 68.354 | +0.01% | 0.9250 | 72.454 | -0.63% | -0.0950 |
| h15 | 68.049 | -0.43% | 0.9250 | 71.932 | -1.35% | -0.0230 |
| h23 | 66.765 | -2.31% | 0.9250 | 71.165 | -2.40% | -0.0010 |
| fixed\_pre | 62.565 | — | 0.9250 | 64.726 | — | -0.0160 |
| base\_h24 | 68.212 | — | 0.9250 | 72.743 | — | 0.0060 |
| h24 | 67.702 | -0.75% | 0.9250 | 72.512 | -0.32% | -0.0290 |
| base\_h37 | 66.580 | — | 0.9250 | 72.106 | — | 0.0890 |
| h37 | 67.668 | +1.63% | 0.9250 | 72.334 | +0.32% | 0.0750 |
| base\_h41 | 68.390 | — | 0.9250 | 72.595 | — | -0.0540 |
| h41 | 67.649 | -1.08% | 0.9240 | 72.299 | -0.41% | -0.0950 |
| base\_h42 | 67.905 | — | 0.9250 | 72.486 | — | 0.1240 |
| h42 | 67.810 | -0.14% | 0.9240 | 71.944 | -0.75% | 0.0300 |
| base\_h45 | 67.043 | — | 0.9245 | 71.814 | — | 0.1245 |
| h45 | 67.038 | -0.01% | 0.9250 | 72.252 | +0.61% | 0.0455 |
| base\_h49 | 66.434 | — | 0.9250 | 71.038 | — | 0.1065 |
| h49 | 66.543 | +0.16% | 0.9250 | 71.662 | +0.88% | 0.1345 |
| fixed\_h49 | 62.181 | -0.61% | 0.9250 | 65.020 | +0.45% | 0.0180 |

In the interleaved comparisons the reference ran in a separate directory
with the original source, shaders,
examples and a byte-identical copy of the executable built at the start.
Reference and candidate runs vary even with the same seed. The observed
differences do not establish that a change to Breakout options can affect
another process. Earlier misses are recorded because the gate applies to
the measured results.

### Reproduce the matched checks

Run the following from a built checkout. In the measured pair the
executable was unchanged from `9157826`, so it could be copied directly
into the clean baseline archive. This command builds the baseline separately
so that the procedure also works after future trainer changes.

```bash
set -euo pipefail
base=$(mktemp -d)
out=$(mktemp -d)
git archive 9157826 src shaders envs runtime examples Makefile | tar -xf - -C "$base"
make -C "$base" metalpuffer
for i in $(seq 1 10); do
    seed=$((41 + i))
    order=("baseline=$base" "candidate=$PWD")
    if ((i % 2 == 0)); then order=("candidate=$PWD" "baseline=$base"); fi
    bash bench/bench.sh -r 1 -n 1 -c "A B" -x "--seed $seed" -o "$out/$i" "${order[@]}"
    for arm in baseline candidate; do
        for cfg in A B; do
            for ext in out jsonl.gz gpu; do
                ln "$out/$i/${arm}_${cfg}_1.$ext" "$out/${arm}_${cfg}_$i.$ext"
            done
        done
    done
done
python3 bench/summarize.py "$out" --md --base baseline
```

For the initial three repeats use
`bash bench/bench.sh -r 1 -n 3 -c "A B" -o "$out" "before=$PWD"`
in a fresh output directory.

## Correctness checks

The README build and checks passed before tuning. The following commands
check the build and the recorded measurements.

```bash
make && make examples
./metalpuffer --test-grad
./metalpuffer --test-env
./metalpuffer --test-algo
python3 -m unittest discover -s bench -p 'test_*.py' -v
python3 -m unittest discover -s bench/v2/tests -p 'test_*.py'
python3 bench/looped_m4/test_bench.py
python3 bench/looped_m4/test_slots.py
python3 -m unittest discover -s bench/logs/h2h-b48/tools -p 'test_*.py'
```

The final build passed all 28 gradient checks and the additional parity
checks, including FlashPPO. The three environment comparisons, two physics
checks, 32 algorithm checks, 22 top-level bench tests, 37 v2 tests, 18
looped-M4 harness tests and 8 self-play statistics tests passed. The new
benchmark tests check the strict time boundaries, seed counts, finite values,
final returns, recorded trajectories and both matched control series.

The three-slot and stock MLP checks passed at depths 1, 2 and 4. All
684 cross-platform Python tests and the strict and FMA Breakout, Squared
and Admiral C reference checks passed. The Squared test skipped its glibc
`rand_r` comparison on macOS. My initial invocation of the strict C check
from the wrong directory could not open its configuration. Running from
`bench/cross-platform` as its Makefile does fixed the invocation. The
additional checks were

```bash
make -C bench/cross-platform all eval cuda-emu admiral admiral-port-cpu admiral-cuda-emu admiral-metal
(
    cd bench/cross-platform
    ./build/test_breakout_ref_strict
    ./build/test_breakout_ref_fma
    ./build/test_squared_ref
    ./build/test_admiral_ref
)
python3 -m unittest discover -s bench/cross-platform/tests -p 'test_*.py'
python3 bench/looped_m4/test_stock_mlp.py
```

## Baseline on this M4

The M4 Mac mini has 10 GPU cores, 16 GB unified memory and macOS 26.5.1.
Low Power Mode was off. The build used runtime MSL. Each training run used
a new process and the usual JSONL logging, serially on the same GPU.
`make && make examples` succeeded. The original gradient checks passed
(28/28 and the parity checks), as did the three environment comparisons,
two physics checks, all 32 algorithm checks, and the 15 bench, 37 v2 and
18 looped-M4 Python tests.

### Original configuration C

| Seed | Training s | Steps | Total SPS | Final return | First step ≥20 | First s | Sustained from step | From s | Process s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 4.6671 | 240,123,904 | 51,450,334 | 20.297 | 97,517,568 | 1.8975 | 236,978,176 | 4.6056 | 4.7293 |
| 43 | 4.5965 | 240,123,904 | 52,240,075 | 20.375 | 86,507,520 | 1.6464 | 193,462,272 | 3.7034 | 4.6616 |
| 44 | 4.6832 | 240,123,904 | 51,273,510 | 20.322 | 103,284,736 | 2.0081 | 236,191,744 | 4.607 | 4.7470 |
| 45 | 4.8155 | 240,123,904 | 49,864,724 | 20.361 | 92,012,544 | 1.7903 | 199,229,440 | 4.0115 | 4.8795 |
| 46 | 4.8515 | 240,123,904 | 49,495,041 | 20.330 | 95,682,560 | 1.9651 | 234,618,880 | 4.7434 | 4.9181 |
| 47 | 4.7283 | 240,123,904 | 50,784,428 | 20.398 | 98,566,144 | 1.9251 | 235,929,600 | 4.6396 | 4.7929 |
| 48 | 5.0731 | 240,123,904 | 47,333,014 | 20.734 | 85,983,232 | 1.9488 | 203,948,032 | 4.3171 | 5.1426 |
| 49 | 4.7575 | 240,123,904 | 50,473,154 | 19.896 | 106,168,320 | 2.0869 | — | — | 4.8240 |
| 50 | 4.8396 | 240,123,904 | 49,616,356 | 20.580 | 111,673,344 | 2.2113 | 227,016,704 | 4.565 | 4.9092 |
| 51 | 5.0119 | 240,123,904 | 47,910,398 | 20.406 | 99,614,720 | 2.0767 | 224,919,552 | 4.6975 | 5.0756 |

The median first hit was at 98.04M steps (1.957 s). Among the nine runs that finished
above 20, sustained success began at a median 227.02M (4.606 s). No common sustained
crossing existed. Seed 49 finished below 20 in both cache modes. The ten
warm runs had a median of 4.7865 s at 50.17M SPS, 2.1% faster than the published
4.89 s. Cold runs had a median of 4.97095 s at 48.31M SPS.

### Original C with the application archive disabled

| Seed | Training s | Steps | Total SPS | Final return | First step ≥20 | First s | Sustained from step | From s | Process s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 4.9788 | 240,123,904 | 48,229,239 | 20.072 | 97,517,568 | 2.0291 | 236,191,744 | 4.8986 | 5.0718 |
| 43 | 4.9643 | 240,123,904 | 48,370,498 | 20.334 | 83,623,936 | 1.7033 | 197,656,576 | 4.0946 | 5.0285 |
| 44 | 4.9776 | 240,123,904 | 48,240,668 | 20.461 | 111,411,200 | 2.3186 | 224,395,264 | 4.6568 | 5.0381 |
| 45 | 5.1234 | 240,123,904 | 46,867,636 | 20.305 | 100,401,152 | 2.0838 | 209,977,344 | 4.4606 | 5.1858 |
| 46 | 5.0297 | 240,123,904 | 47,741,180 | 20.344 | 94,896,128 | 1.9890 | 214,958,080 | 4.4954 | 5.0915 |
| 47 | 5.0517 | 240,123,904 | 47,533,118 | 20.488 | 93,847,552 | 1.9420 | 239,075,328 | 5.0288 | 5.1180 |
| 48 | 4.9178 | 240,123,904 | 48,827,380 | 20.424 | 97,255,424 | 2.0139 | 210,763,776 | 4.3201 | 4.9791 |
| 49 | 4.9034 | 240,123,904 | 48,970,605 | 19.998 | 113,246,208 | 2.2814 | — | — | 4.9635 |
| 50 | 4.9120 | 240,123,904 | 48,884,718 | 20.197 | 110,886,912 | 2.2203 | 228,065,280 | 4.6575 | 4.9737 |
| 51 | 4.9642 | 240,123,904 | 48,371,325 | 20.113 | 114,294,784 | 2.3072 | 239,861,760 | 4.9574 | 5.0251 |

### Where the time went

[Probe source](breakout_1s/profile_costs.py) adds timestamps only to a separate
`git archive` build. [The measurements](breakout_1s/profiles/readme.json) are
medians of three runs per mode in milliseconds. Cold disables MetalPuffer's PSO
archive. The first group precedes the README timer and the last group follows
it. Trainer splits are sampled and overlap the host measurements. The wait
includes execution on the GPU. Adding the rows would double-count work.

| Region | Cold ms | Warm ms |
| --- | ---: | ---: |
| Process launch through entry to main, including caffeinate | 7.316 | 7.267 |
| Parse options | 0.013 | 0.013 |
| Metal device and queue | 15.681 | 13.584 |
| Locate and load or compile shaders | 9.158 | 9.087 |
| Pipeline creation | 5.533 | 8.940 |
| Hardware report and environment selection | 0.025 | 0.027 |
| Network, weights and network buffers | 11.681 | 11.533 |
| Shared and rollout buffers | 4.827 | 4.607 |
| Specializations and workers | 0.474 | 0.410 |
| RNG and initial environment state | 2.054 | 1.980 |
| **Trainer clock** | **4843.892** | **4814.261** |
| First iteration including fixed costs | 7.085 | 6.040 |
| Rollout (sampled) | 2066.652 | 2064.211 |
| GAE (sampled) | 67.958 | 67.269 |
| Training including optimizer (sampled) | 2796.507 | 2682.229 |
| Synchronization (sampled) | 84.787 | 64.579 |
| Host encoding and submission | 136.492 | 125.262 |
| Host waiting for CPU share and GPU | 4604.468 | 4614.029 |
| Episode statistics | 4.259 | 4.028 |
| Open log | 0.073 | 0.085 |
| Intermediate logs | 13.202 | 15.123 |
| Other progress reporting with TUI off | 0.624 | 0.620 |
| Final output and teardown through exit | 4.097 | 4.586 |
| **Launch through exit** | **5058.726** | **4878.017** |

The very first launch of the instrumented copy was much slower than subsequent
ones. Process entry took 485 ms and shader setup took 1,659 ms. That process
took 7.058 s end to end, with 4.844 s inside the original timer. Medians for
individual phases need not occur on the same run. Disabling the application
archive does not flush Apple's compiler and driver caches. A first-ever
installation can take longer to launch than these training times imply.

[GPU counter sample](breakout_1s/profiles/readme.txt) with
`MP_PROFILE_KERNELS=1` on the original command, across 913 iterations.
Encoder markers perturb scheduling, so this is diagnostic only.

| GPU work | ms per iteration | Share |
| --- | ---: | ---: |
| Fused gather, forward, PPO loss and backward | 2.718 | 53.7% |
| Rollout network | 1.384 | 27.3% |
| Breakout step | 0.752 | 14.8% |
| GAE | 0.072 | 1.4% |
| Bootstrap, advantage statistics and copies | 0.088 | 1.7% |
| Reduction and gradient norm | 0.043 | 0.9% |
| AdamW | 0.009 | 0.2% |

The timed fixed cost estimate uses the first iteration minus the mean of all
later iterations. The steady rate uses all steps and time after the first.
For the original schedule the median excess was 0.58 ms. The first-crossing
minimum of 85.983M steps at the best original steady rate of 52.252M SPS
gives an optimistic 1.646 s. Cutting startup cannot make up that difference.

### Final profile

[Three runs in each cache mode](breakout_1s/profiles/h49.json) using the separate
instrumented binary. All values are medians in milliseconds. The host, GPU
and sampled trainer times overlap. The uninstrumented results above decide the pass.

| Region | Cold ms | Warm ms |
| --- | ---: | ---: |
| Launch to start of trainer clock | 49.751 | 53.790 |
| Process launch through main | 7.564 | 7.488 |
| Metal device and queue | 13.944 | 14.031 |
| Shader setup | 9.045 | 9.069 |
| Pipelines | 5.610 | 9.124 |
| Network and rollout allocation | 12.183 | 12.318 |
| Training clock | 877.893 | 877.193 |
| Rollout (sampled) | 401.656 | 399.674 |
| GAE (sampled) | 15.592 | 15.817 |
| Update including optimizer (sampled) | 460.672 | 460.224 |
| Sync (sampled) | 9.644 | 5.789 |
| Host submit | 49.124 | 47.461 |
| Wait for CPU share and GPU | 813.401 | 813.606 |
| Episode statistics | 2.276 | 1.010 |
| Log open and intermediate logs | 10.534 | 8.319 |
| Other progress reporting | 0.318 | 0.300 |
| Teardown | 3.990 | 4.094 |
| Process launch through exit | 931.769 | 935.211 |

[GPU counters for H49](breakout_1s/profiles/h49.txt) include the host submission and deferred work statistics.
Per-iteration costs must account for the change in batch size. The table also
reports milliseconds per million samples on the GPU timeline.

| GPU component | C ms/iter | Selected ms/iter | C ms/M | Selected ms/M |
| --- | ---: | ---: | ---: | ---: |
| Policy rollout | 1.384 | 0.523 | 5.28 | 5.67 |
| Breakout step | 0.752 | 0.339 | 2.87 | 3.68 |
| Bootstrap | 0.040 | 0.021 | 0.15 | 0.23 |
| GAE | 0.072 | 0.031 | 0.27 | 0.34 |
| Advantage statistics | 0.036 | 0.008 | 0.14 | 0.09 |
| FlashPPO forward, loss and backward | 2.718 | 0.934 | 10.37 | 10.13 |
| Gradient reduction | 0.033 | 0.018 | 0.13 | 0.20 |
| Gradient norm | 0.010 | 0.005 | 0.04 | 0.05 |
| AdamW | 0.009 | 0.005 | 0.03 | 0.05 |
| Copy | 0.012 | 0.007 | 0.05 | 0.08 |

### Reproduce the timing breakdown

Finer probes run separately from scored runs. The first command reports
GPU counter timings and the second builds an instrumented copy of the
original engine in a temporary directory. The unchanged timer and application
binary are used for all scored runs.

```bash
MP_CPU_SHARE=0.39 MP_PROFILE_KERNELS=1 MP_CPU_SHARE_DEBUG=1 caffeinate -i -s ./metalpuffer --env breakout --arch mlp --layers 1 --hidden 64 --num-envs 3840 --bptt 24 --epochs 1 --minibatches 1 --total-steps 44000000 --no-tui --ent-coef 0 --lr 0.01 --gae-lambda 0.99 --gamma 0.999 --vf-coef 0.25 --max-grad-norm 0.2 --seed 42 --log probe.jsonl
MP_CPU_SHARE=0.39 python3 bench/breakout_1s/profile_costs.py costs.json --flags '--env breakout --arch mlp --layers 1 --hidden 64 --num-envs 3840 --bptt 24 --epochs 1 --minibatches 1 --total-steps 44000000 --no-tui --ent-coef 0 --lr 0.01 --gae-lambda 0.99 --gamma 0.999 --vf-coef 0.25 --max-grad-norm 0.2' --samples 3
```

## Experiment log

### Batch size and entropy

H01 cut the budget to 48M and saved 3.87 s, but its median return fell to 3.691.
H02 quartered the environment count, trading 11.5M SPS for four times the updates.
All ten seeds crossed 20 at some point, yet only one passed at the end. H03 lowered
the entropy coefficient to 0.001 and got seven across the line. All three rejected.

[H03 counters](breakout_1s/profiles/h03.txt) put 0.800 ms per iteration into policy
rollout and the environment, and 0.675 ms into FlashPPO. Uninstrumented median
score climbed from 8.37 at 12M to 19.13 at 24M and just 20.18 at 48M. Median
episode length went from 935 to 971 in that second half. The optimistic floor is
24.904M first-crossing steps / 53.588M steady SPS + 0.00065 s = **0.465 s**.
These extrema came from different runs. The estimate guides the search
but cannot predict the time to train ten reliable policies.

### Learning rate and horizon

H04 doubled the rate. All ten reached 20 by the end but took 1.219 s median,
with first crossings as early as 16.974M. H05 ran for 36M and passed 42–51,
but seed 1048 ended at 19.783 despite a prior crossing. Reject. H06's shorter
horizon improved throughput to 44.01M but seed 45 collapsed to entropy 0.016
and a mean episode of 28.51 steps. Reject. The optimistic floor is now
16.974M / 53.588M + 0.00065 = **0.317 s**.

The [H05 profile](breakout_1s/profiles/h05.txt) and the per-seed curves
separate stability from dispatch cost. At 18M steps the held-out median was
19.118 but the worst seed was at −0.432. The eventual miss finished with
length 956 vs the cohort median of 984. H06 saved about 0.19 ms per
rollout and added 0.03 ms per update at the midpoint. Its midpoint return
fell to 9.54. Keep the longer horizon for the next throughput probe.
Subsequent confirmations use a fresh consecutive block of ten, incrementing
the starting seed by 1000 for each new finalist.

### Throughput and confirmation

H07's rollout autotuner picked the original single encoder in all ten runs.
The 9.55 ms median difference from H05 was smaller than normal timing variation.
H08 raised the learning rate to 0.009 and cleared the time and return gates on
the development, cold and warm blocks. The cold minimum was 20.441 and the worst
time was 0.9723 s. The Duel Arena control fell from 0.054 to −0.095. Reject H08
under the control gate. No trainer changes were present. H09 restored the larger
rollout batch and reached 52.07M SPS, but its median return dropped to 15.317.
The most optimistic observed floor is **0.310 s**, 16.581M / 53.588M + 0.00065.

[H08](breakout_1s/profiles/h08.txt) vs [H09](breakout_1s/profiles/h09.txt)
show 0.685 vs 2.793 ms for the fused update on 1× vs 4× as many samples.
The speedup per step came from rollout and amortizing per-iteration work.
With counters enabled the deferred CPU share fell from 70% to 50%, the
average GPU wait for that work rose from 8.4 to 192.4 µs, and the final
unprofiled median entropy rose from 0.372 to 0.774. At 336 updates, H09
needed more progress per update. The next group tests that directly.

### Policy updates at full batch size

H10's lower value weight dropped median final return to 10.127 and H12's uniform
initialization reached only 12.361. With [H11](breakout_1s/profiles/h11.txt),
online network normalization improved H09's return to 19.422 but only three
seeds passed and it cost 0.179 s. The separate statistics kernel cost 0.468 ms
per iteration. The rollout network cost 0.241 ms more and the update 0.405 ms
more. The optimizer stayed at 0.009 ms. Reject all three. The observed floor
remains 16.581M / 53.588M + 0.00065 = **0.310 s**. Try a batch halfway between
the fast and the reliable shapes and test how much credit assignment matters.

### Credit assignment at 4,096 environments

H13 recovered most of the lost return but three seeds missed. H14 shortened the
discount horizon and no seed passed. H15 extended GAE to 0.99 and all three blocks
passed the Breakout checks, with only 10.6 ms to spare on the cold median. The
Duel Arena control fell to −0.023. Reject H15. No changes had been made to the
trainer, shared benchmark defaults or shaders. That same program returned from
−0.106 to 0.172 on Duel Arena with seed 42 across these controls. Retain the
default control gate and add a before/after check with `MP_CPU_SHARE=0.25` to
separate the adaptive work split from the effect of changing a Breakout command.

The [H15 counters](breakout_1s/profiles/h15.txt) show 1.564 ms for FlashPPO
(51.1%), 1.327 ms for policy rollout plus environment steps (43.4%), 0.041 ms
for reductions and 0.010 ms for AdamW per iteration. With two minibatches,
CPU waits on the GPU timeline averaged 20.1 µs for the synchronous job and
23.4 µs for the deferred job. One contiguous minibatch avoids the synchronous
job. Test whether that recovers throughput without losing policy quality.
The best observed floor remains 16.581M / 53.588M + 0.00065 = **0.310 s**.

### Contiguous minibatch

H16 saved 77 ms vs H15 but only two seeds finished above 20. H17 cut horizon to
24 and the first ten passed, then 4045 and 4049 missed on cold launch. H18's
shorter horizon saved 37 ms but only three policies passed. Reject all three.

[H17](breakout_1s/profiles/h17.txt) and [H18](breakout_1s/profiles/h18.txt)
had 56 and 40 measured encoders per iteration. With the same 98,304 samples,
policy plus environment time fell from 0.937 to 0.827 ms. The update was almost
flat at 1.051 vs 1.027 ms. Mean GPU wait for the deferred job was 26.3 vs
28.8 µs. H18 seed 51 still had entropy 0.927 and mean episode length 229 at
the end, compared with 0.334 and 971 on seed 43. The floor remains
16.581M / 53.588M + 0.00065 = **0.310 s**. Preserve temporal context while
testing smaller updates and faster policy learning.

### Smaller batches and a faster step size

H19 and H20 were unstable with 20 and 16 steps at 4,096 environments.
[H19](breakout_1s/profiles/h19.txt) showed the GPU waiting for 153 of 535
CPU jobs, 384 µs per job on average. H20's weakest run finished with a mean
episode length of only 267. [H21](breakout_1s/profiles/h21.txt) raised the
learning rate at horizon 24. It cut the median sustained crossing among
successful runs by 10.57M steps vs H17 but seeds 49 and 51 missed at the end.
Seed 51 fell from 20.46 at 75% to 19.83, with average episode length falling
from 983 to 959. All three rejected. The floor remains
16.581M / 53.588M + 0.00065 = **0.310 s**. Focus next on reliable late learning.

### Longer credit assignment with a single batch

H22 removed the entropy bonus and reached 50.58M SPS cold, but seed 5050
finished at 19.719. H23 allowed another 3M steps. Breakout passed all three
blocks. The controls fell 2.31% and 2.40% in throughput and Duel Arena's
median return dropped to −0.001. Reject both. Other GPU activity reached
16.9% during one control. Starting at H24, compare against an interleaved
copy of the baseline, alternating at each configuration and repetition
using the same `bench.sh` with no retries. The original results stay in
the table. The fixed 25% CPU split also produced Duel Arena returns from
−0.053 to 0.076 for the same seed, so this split alone does not make the
benchmark deterministic.

H24 extended the discount factor to 0.999 at 44M. Its cold and warm ten-seed
runs passed. The matched Duel Arena median went from 0.006 to −0.029, so
reject H24. For [H23](breakout_1s/profiles/h23.txt) and
[H24](breakout_1s/profiles/h24.txt), counters showed 1.023 and 1.026 ms
for the update and 0.941 ms each for policy plus environment. H24's steady
CPU share was 37.1% in the diagnostic run, with 21.3 µs mean GPU wait for
the deferred job. Its cold median final return rose by 0.129 compared to
H23 at 3.05M fewer steps. The optimistic floor remains **0.310 s**.
Measure how much of the training budget that increase buys.

### Forty million steps

H25's 40M budget left seeds 42 and 51 below 20. H26 added the existing
V-trace correction to the deferred gradients, but 45 and 47 still missed.
H27 used cosine decay with a 15% floor, improving the worst final return
to 19.984. Reject all three. Over the last 40 iterations the minimum per-seed
mean improved from 17.751 to 19.136 to 20.124, but that diagnostic never
replaces the final score. Median KL rose from 0.000047 in H25 to 0.000262
in H27 with zero median clipping. [H27's profile](breakout_1s/profiles/h27.txt)
showed 1.024 ms for FlashPPO, 0.949 ms for rollout plus environment and
18.2 µs average wait for the deferred job. With the optimistic floor still
at **0.310 s**, test a slightly longer cosine run to improve the margin.

### Schedule length and CPU balance

H28 lengthened the cosine run to 43M. All ten development seeds passed but
four cold and one warm seed missed. H29 used unshortened GAE traces and
missed once. [H30](breakout_1s/profiles/h30.txt) fixed CPU share near the
observed mean. The population standard deviation of elapsed time fell from
11.84 ms in H24 to 9.17 ms. Mean GPU wait fell to 17.8 µs but the median
time increased 27.65 ms and two seeds missed. Reject all three. The measured
optimistic floor remains **0.310 s**. Keep the work split and tune PPO's
update for the next set.

### Clipping and early instability

H31 used 0.014 instead of 0.012 and five seeds missed. H32 halved the PPO
clip and H33 widened it to 0.3, with seven and five passing seeds respectively.
Reject all three. The median fraction clipped over iterations 1–112 was
0.24% for H24, 3.665% for [H32](breakout_1s/profiles/h32.txt) and 0% for
H33. Maximum KL rose to 0.0995 for H33 vs 0.0583 for H24. The worst seed's
median second-quarter return fell to −0.006 for H33. H32's FlashPPO cost was
still 1.029 ms per iteration. Floor **0.310 s**. Restore the default clip
and seek less early instability.

### Critic and gradient magnitudes

H34's lower learning rate and H35's small entropy bonus both yielded nine
successful seeds. H36 doubled the critic coefficient and six passed. Reject.
Across the first quarter, doubling the critic weight increased median gradient
norm from 0.151 to 0.306 and the fraction above 0.5 from 10.27% to 31.34%.
Median value loss improved from 0.270 to 0.253, but median episode length at
the end fell from 991 to 983. [H36's update](breakout_1s/profiles/h36.txt)
took 1.080 ms. Floor **0.310 s**. Test the opposite direction and regularization.

### Smaller critic contribution

H37 lowered the value coefficient to 0.25. Early median gradient norm fell to 0.0995
and the fraction over 0.5 to 2.59%. [The profiler](breakout_1s/profiles/h37.txt)
recorded 1.080 ms per update and 0.938 ms per rollout plus environment. On the
cold block the median sustained crossing improved from H24's 38.39M to 34.36M.
Both confirmation blocks passed. The paired Duel Arena return fell from 0.089
to 0.075. Although 0.075 exceeds the first baseline of 0.054, reject H37 under
the paired comparison.

H38 lowered the value coefficient another 0.05. One cold run finished at 19.898.
H39 added 0.05 decay to H37. Two cold and two warm runs missed, so both were
rejected. The worst cold seed's median over the final 64 iterations fell from
20.288 in H37 to 20.261 in H38 and 19.139 in H39. Median final entropy rose
to 0.624 in H39 vs 0.561 in H37. [H39](breakout_1s/profiles/h39.txt) showed
1.041 ms per update and 0.937 ms for rollout plus environment. The optimistic
floor remains **0.310 s**. H37 had the most margin late in training. Test more
steps before changing the shape again.

### More steps and smaller gradient caps

H40 added 2M steps, but cold seed 12050 never crossed 20 and finished at 17.029.
H41 reduced the gradient cap to 0.2 on H37 instead, with a cold median sustained
crossing of 35.49M and no misses in development or confirmation. The paired
returns dropped from 0.925 to 0.924 on Squared and −0.054 to −0.095 on Duel
Arena. Both trials were rejected. The [H41 counters](breakout_1s/profiles/h41.txt)
show 1.023 ms per update and 0.939 ms for rollout plus environment. Its host
encoding and submission time was 0.297 ms per iteration, overlapping GPU work.

H42 used 3,840 environments for 478 updates. It passed both Breakout blocks.
The control returns dropped from 0.925 to 0.924 and from 0.124 to 0.030.
Reject. [H42](breakout_1s/profiles/h42.txt) reduced policy rollout to 0.522 ms
per iteration and environment stepping to 0.337 ms, with 1.013 ms for FlashPPO.
Median first crossing in the cold block fell to 25.39M steps and the median
sustained crossing to 34.65M. The optimistic floor still combines 16.581M
steps and 53.588M steady SPS with 0.65 ms overhead for **0.310 s**.

One H42 baseline run had 28.3% other GPU activity. Instead of repeating seed
42 with the baseline always first, the next comparison uses ten matched seed
pairs, 42–51, alternating baseline-first and candidate-first. Use both median
throughputs and both median final returns under the same limits. Keep every
run, including any background interference. The shared commands and the
executables remain unchanged.

### Entropy collapse

H43 cut 2M steps from H41 and H44 reduced H42 to 3,584 environments.
Both passed cold and failed a warm seed. On seed 15044, H43's return went
from 10.5 at iteration 121 to −0.82 at 161. Entropy fell below 0.15 at
iteration 223 and ended at 0.0092. H44's seed 16047 crossed the same entropy
threshold at iteration 169 and ended at 0.0111. Both final returns were
negative. Reject both. H45 reduced the learning rate to 0.010 on H42 to
address the collapse.

All twenty H45 confirmation runs finished above 20. [H45](breakout_1s/profiles/h45.txt)
measured 1.028 ms for the fused update, 0.905 ms for policy plus environment
and 18.1 µs of mean GPU wait for deferred work. Reject on Duel Arena's
matched median return (0.1245 to 0.0455). The optimistic floor remains
16.581M / 53.588M + 0.00065 = **0.310 s**.

In all ten matched H45 Duel Arena pairs the logged episode return already
differed on iteration one. The first difference in the printed policy loss,
value loss, KL or gradient norm was at iteration 10.5 in the median. The
[environment](../examples/gpu_duel_arena.metal) records many episodes in
parallel through an [atomic write index](../src/metal_ctx.hpp). Completion
order can affect the last 512 episodes even when the policy is identical.
Adaptive CPU sharing can also change later updates. The executables and
shader sources compared byte for byte. None of these paths was changed.
Continue to require the observed paired medians to pass, and retain all
the earlier measurements.

### Balancing CPU work

H46 shortened H45 to 41M steps. H47 tested its rate at 4,096 environments.
Both had two misses on development and their timing standard deviations were
61.75 and 52.12 ms. H48 set the CPU share to 35% for Breakout. The deviation
fell to 6.31 ms from H45's 28.59 ms. All development and confirmation
scores cleared 20, but at 48.65M cold SPS it was slower per step than the
published 49.06M and its development median time rose by 20 ms. Do not
select it. [H48](breakout_1s/profiles/h48.txt) measured 1.002 ms of FlashPPO,
0.863 ms of rollout including the environment, and 374 µs of mean CPU
lead time on the deferred job. The floor remains **0.310 s**. Test whether
a modestly larger fixed share can put that slack to use.

### Selected configuration

**Keep H49.** Raising the fixed CPU share to 39% cut the H48 development
median from 0.91135 to 0.88045 s. The confirmation seeds were 19042–19051,
the next unused ten-seed block. All cold and warm runs passed. Median cold
time fell from the original C's 4.97095 to 0.88085 s, throughput rose from
48.31M to 50.01M SPS and final return rose from 20.3195 to 20.5715.
The new command took 478 iterations. At 90% of its budget, nine of the
ten cold runs were at 20. All ten were at 20 by the last iteration.

The ten paired control seeds showed no loss in either median final return.
Squared and Duel Arena throughput changed by +0.16% and +0.88% respectively.
On the extra matched fixed-share check, the respective changes were
−0.61% and +0.45%, also without a drop in median final return. These
comparisons are against their paired reference runs. The separate original
three-repeat Squared series was 68.35M, faster than both sides of the
later matched test. The shared trainer remained byte-identical throughout.

The single kept change is a reproducible Breakout command. All intermediate
experiments were per-process options, with no changes to the engine and
no carryover of weights, optimizer state, RNG state or monitoring statistics.
The machine ran one training process at a time to avoid overlapping GPU work.

## Trial results

Each row is a complete ten-run block. The
[trial manifest](breakout_1s/experiments.jsonl) records the hypothesis,
anticipated saving, command flags, starting seed and environment overrides
before each block. [Run records](breakout_1s/results/runs.csv) contain both
the console final return and the final JSONL value. No run was retried or
excluded. Trajectories for the original and final configurations give the
return and time at every iteration in
[the results directory](breakout_1s/results/).

The main time, SPS, final return and launch-through-exit time are separate
medians. The two crossing columns count steps in millions. They are medians
only among seeds with the corresponding crossing. A dash means none.
The count column uses final scores only. The parent column identifies the
comparison for each hypothesis. The change column lists only the differences
from that parent. A configuration was rejected if any confirmation or
regression check missed. H49 is the only selected configuration.

| Trial | Parent | Change | Steps M | M SPS | Median s | Worst s | Median final | Min final | ≥20 | First M | Sustained M | Process s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| readme | — | README configuration C | 240.124 | 50.17 | 4.78650 | 5.0731 | 20.3680 | 19.896 | 9 | 98.04 | 227.02 | 4.8517 |
| cold_readme | readme | Disable the pipeline archive | 240.124 | 48.31 | 4.97095 | 5.1234 | 20.3195 | 19.998 | 9 | 98.96 | 224.40 | 5.0333 |
| h01 | readme | steps 48000000 | 48.234 | 52.40 | 0.92045 | 1.0221 | 3.6910 | 2.990 | 0 | - | - | 0.9801 |
| h02 | h01 | num-envs 2048 | 48.038 | 40.92 | 1.17385 | 1.1974 | 19.8500 | 19.570 | 1 | 35.95 | 45.02 | 1.2244 |
| h03 | h02 | ent-coef 0.001 | 48.038 | 41.02 | 1.17110 | 1.2018 | 20.1815 | 19.758 | 7 | 30.24 | 44.30 | 1.2222 |
| h04 | h03 | lr 0.006 | 48.038 | 39.42 | 1.21865 | 1.3985 | 20.8200 | 20.414 | 10 | 19.76 | 25.20 | 1.2723 |
| h05 | h04 | steps 36000000 | 36.045 | 40.60 | 0.88775 | 0.9591 | 20.6530 | 20.227 | 10 | 19.60 | 28.05 | 0.9383 |
| h05_cold | h05 | Cold 1042–1051 | 36.045 | 39.50 | 0.91255 | 0.9997 | 20.5125 | 19.783 | 9 | 19.43 | 28.77 | 0.9631 |
| h06 | h05 | num-envs 8192, bptt 8 | 36.045 | 44.01 | 0.81895 | 0.8304 | 18.3830 | -0.910 | 3 | 32.57 | 35.72 | 0.8708 |
| h07 | h05 | fused-env-rollout on | 36.045 | 41.04 | 0.87820 | 0.9410 | 20.3155 | 20.109 | 10 | 19.66 | 27.69 | 0.9299 |
| h08 | h05 | lr 0.009 | 36.045 | 41.10 | 0.87695 | 0.9133 | 20.6740 | 20.430 | 10 | 18.64 | 23.17 | 0.9285 |
| h08_cold | h08 | Cold 2042–2051 | 36.045 | 40.25 | 0.89545 | 0.9723 | 20.5970 | 20.441 | 10 | 19.23 | 25.92 | 0.9423 |
| h08_warm | h08 | Warm 2042–2051 | 36.045 | 40.94 | 0.88050 | 0.9390 | 20.7255 | 20.174 | 10 | 19.92 | 24.61 | 0.9323 |
| h09 | h08 | num-envs 8192, steps 44000000 | 44.040 | 52.07 | 0.84580 | 0.8598 | 15.3175 | 8.367 | 0 | - | - | 0.9064 |
| h10 | h09 | vf-coef 0.05 | 44.040 | 51.98 | 0.84730 | 0.8648 | 10.1270 | 5.682 | 0 | - | - | 0.9114 |
| h11 | h09 | obs-rms on | 44.040 | 42.97 | 1.02500 | 1.0636 | 19.4220 | 14.814 | 3 | 35.13 | 35.13 | 1.0891 |
| h12 | h09 | init uniform | 44.040 | 51.39 | 0.85700 | 0.8723 | 12.3610 | 8.871 | 0 | - | - | 0.9204 |
| h13 | h09 | num-envs 4096 | 44.040 | 44.93 | 0.98030 | 1.2161 | 20.3760 | 19.590 | 7 | 31.39 | 36.83 | 1.0557 |
| h14 | h13 | gamma 0.95 | 44.040 | 45.66 | 0.96445 | 1.0136 | 19.4625 | 19.090 | 0 | 39.58 | - | 1.0256 |
| h15 | h13 | gae-lambda 0.99 | 44.040 | 45.68 | 0.96415 | 1.0270 | 20.5225 | 20.102 | 10 | 30.93 | 40.83 | 1.0220 |
| h15_cold | h15 | Cold 3042–3051 | 44.040 | 44.52 | 0.98940 | 1.0387 | 20.4880 | 20.205 | 10 | 31.52 | 38.99 | 1.0400 |
| h15_warm | h15 | Warm 3042–3051 | 44.040 | 44.75 | 0.98420 | 1.0353 | 20.5575 | 20.221 | 10 | 31.00 | 35.72 | 1.0442 |
| h16 | h15 | minibatches 1 | 44.040 | 49.66 | 0.88680 | 0.9257 | 19.6680 | 16.191 | 2 | 40.63 | 43.25 | 0.9466 |
| h17 | h16 | bptt 24 | 44.040 | 48.99 | 0.89890 | 0.9143 | 20.2715 | 20.121 | 10 | 29.93 | 41.88 | 0.9577 |
| h17_cold | h17 | Cold 4042–4051 | 44.040 | 48.91 | 0.90040 | 0.9560 | 20.2230 | 19.746 | 8 | 28.85 | 41.09 | 0.9526 |
| h18 | h17 | num-envs 6144, bptt 16 | 44.040 | 51.12 | 0.86145 | 0.8702 | 19.7180 | 3.307 | 3 | 29.79 | 35.19 | 0.9195 |
| h19 | h17 | bptt 20 | 44.073 | 34.39 | 1.28175 | 1.3009 | 8.1740 | 4.318 | 0 | - | - | 1.3472 |
| h20 | h18 | num-envs 4096 | 44.040 | 44.77 | 0.98370 | 1.0735 | 10.5915 | 4.188 | 3 | 20.97 | 34.87 | 1.0413 |
| h21 | h17 | lr 0.012 | 44.040 | 45.42 | 0.96970 | 0.9799 | 20.5950 | 19.830 | 8 | 24.92 | 31.31 | 1.0306 |
| h22 | h21 | ent-coef 0 | 44.040 | 50.00 | 0.88080 | 0.9530 | 20.4590 | 20.072 | 10 | 28.11 | 36.96 | 0.9385 |
| h22_cold | h22 | Cold 5042–5051 | 44.040 | 50.58 | 0.87070 | 0.9174 | 20.3555 | 19.719 | 9 | 29.79 | 38.04 | 0.9232 |
| h23 | h22 | steps 47000000 | 47.088 | 50.48 | 0.93285 | 0.9621 | 20.4270 | 20.129 | 10 | 28.02 | 38.44 | 0.9922 |
| h23_cold | h23 | Cold 6042–6051 | 47.088 | 50.22 | 0.93760 | 0.9664 | 20.3475 | 20.145 | 10 | 28.21 | 37.55 | 0.9914 |
| h23_warm | h23 | Warm 6042–6051 | 47.088 | 49.17 | 0.95760 | 0.9743 | 20.4435 | 20.180 | 10 | 28.36 | 39.57 | 1.0154 |
| h24 | h22 | gamma 0.999 | 44.040 | 50.76 | 0.86750 | 0.9032 | 20.4745 | 20.332 | 10 | 28.26 | 36.52 | 0.9234 |
| h24_cold | h24 | Cold 7042–7051 | 44.040 | 50.74 | 0.86790 | 0.8945 | 20.4765 | 20.213 | 10 | 28.07 | 38.39 | 0.9210 |
| h24_warm | h24 | Warm 7042–7051 | 44.040 | 50.61 | 0.87025 | 0.8944 | 20.3995 | 20.158 | 10 | 29.54 | 36.67 | 0.9268 |
| h25 | h24 | steps 40000000 | 40.010 | 48.62 | 0.82295 | 1.0512 | 20.4860 | 18.145 | 8 | 27.72 | 36.96 | 0.8800 |
| h26 | h25 | vtrace-lag on | 40.010 | 49.64 | 0.80595 | 0.8812 | 20.4395 | 19.586 | 8 | 29.34 | 37.06 | 0.8625 |
| h27 | h25 | lr-schedule cosine, min-lr-ratio 0.15 | 40.010 | 50.32 | 0.79505 | 0.8340 | 20.4445 | 19.984 | 9 | 26.84 | 34.21 | 0.8511 |
| h28 | h27 | steps 43000000 | 43.057 | 50.88 | 0.84625 | 0.8792 | 20.3455 | 20.037 | 10 | 27.23 | 35.59 | 0.9018 |
| h28_cold | h28 | Cold 8042–8051 | 43.057 | 44.35 | 0.97330 | 1.0443 | 20.1885 | 19.895 | 6 | 30.82 | 35.05 | 1.0260 |
| h28_warm | h28 | Warm 8042–8051 | 43.057 | 47.89 | 0.89920 | 1.0641 | 20.4765 | 19.705 | 9 | 26.79 | 36.67 | 0.9567 |
| h29 | h24 | gae-lambda 1 | 44.040 | 49.36 | 0.89225 | 0.9968 | 20.3615 | 19.121 | 9 | 27.82 | 37.65 | 0.9500 |
| h30 | h24 | MP_CPU_SHARE=0.375 | 44.040 | 49.20 | 0.89515 | 0.9141 | 20.4180 | 19.879 | 8 | 28.36 | 35.59 | 0.9513 |
| h31 | h24 | lr 0.014 | 44.040 | 48.24 | 0.91290 | 1.1909 | 20.2500 | 5.920 | 5 | 28.95 | 33.23 | 0.9683 |
| h32 | h24 | clip-coef 0.1 | 44.040 | 49.83 | 0.88385 | 1.0168 | 20.2160 | 19.633 | 7 | 35.49 | 43.45 | 0.9414 |
| h33 | h24 | clip-coef 0.3 | 44.040 | 50.41 | 0.87370 | 0.9332 | 19.9375 | 2.402 | 5 | 34.31 | 41.68 | 0.9305 |
| h34 | h24 | lr 0.011 | 44.040 | 49.72 | 0.88585 | 0.9495 | 20.2790 | 19.906 | 9 | 30.08 | 39.52 | 0.9455 |
| h35 | h24 | ent-coef 0.002 | 44.040 | 49.16 | 0.89580 | 0.9816 | 20.3000 | 19.016 | 9 | 30.38 | 39.22 | 0.9535 |
| h36 | h24 | vf-coef 1 | 44.040 | 50.17 | 0.87785 | 0.9005 | 20.3000 | 19.316 | 6 | 29.59 | 38.39 | 0.9344 |
| h37 | h24 | vf-coef 0.25 | 44.040 | 50.38 | 0.87410 | 0.9425 | 20.6280 | 20.242 | 10 | 26.44 | 37.50 | 0.9309 |
| h37_cold | h37 | Cold 9042–9051 | 44.040 | 50.31 | 0.87540 | 0.8976 | 20.4950 | 20.258 | 10 | 28.02 | 34.36 | 0.9272 |
| h37_warm | h37 | Warm 9042–9051 | 44.040 | 46.89 | 0.93920 | 0.9747 | 20.3710 | 20.145 | 10 | 29.98 | 38.73 | 1.0012 |
| h38 | h37 | vf-coef 0.2 | 44.040 | 50.54 | 0.87140 | 0.9073 | 20.4620 | 20.246 | 10 | 26.39 | 36.62 | 0.9271 |
| h38_cold | h38 | Cold 10042–10051 | 44.040 | 50.14 | 0.87830 | 0.9074 | 20.4365 | 19.898 | 9 | 25.80 | 35.88 | 0.9298 |
| h38_warm | h38 | Warm 10042–10051 | 44.040 | 48.39 | 0.91020 | 0.9780 | 20.3985 | 20.213 | 10 | 28.31 | 35.19 | 0.9677 |
| h39 | h37 | wd 0.05 | 44.040 | 49.77 | 0.88485 | 0.8976 | 20.3790 | 20.109 | 10 | 28.66 | 39.37 | 0.9405 |
| h39_cold | h39 | Cold 11042–11051 | 44.040 | 50.00 | 0.88085 | 0.9877 | 20.3155 | 19.498 | 8 | 30.77 | 38.58 | 0.9320 |
| h39_warm | h39 | Warm 11042–11051 | 44.040 | 48.81 | 0.90230 | 0.9268 | 20.3895 | 19.910 | 8 | 29.98 | 38.19 | 0.9590 |
| h40 | h37 | steps 46000000 | 46.006 | 50.52 | 0.91065 | 0.9402 | 20.5380 | 20.219 | 10 | 26.44 | 35.54 | 0.9664 |
| h40_cold | h40 | Cold 12042–12051 | 46.006 | 49.38 | 0.93170 | 0.9758 | 20.4930 | 17.029 | 9 | 28.11 | 39.62 | 0.9844 |
| h40_warm | h40 | Warm 12042–12051 | 46.006 | 49.91 | 0.92175 | 0.9502 | 20.5445 | 20.338 | 10 | 29.10 | 37.99 | 0.9821 |
| h41 | h37 | max-grad-norm 0.2 | 44.040 | 49.79 | 0.88460 | 1.0166 | 20.5685 | 20.254 | 10 | 26.25 | 33.18 | 0.9422 |
| h41_cold | h41 | Cold 13042–13051 | 44.040 | 50.46 | 0.87275 | 0.8950 | 20.5585 | 20.395 | 10 | 26.15 | 35.49 | 0.9244 |
| h41_warm | h41 | Warm 13042–13051 | 44.040 | 49.36 | 0.89225 | 0.9016 | 20.5330 | 20.375 | 10 | 26.49 | 36.42 | 0.9485 |
| h42 | h41 | num-envs 3840 | 44.052 | 50.14 | 0.87860 | 0.8977 | 20.5030 | 20.258 | 10 | 24.88 | 34.01 | 0.9337 |
| h42_cold | h42 | Cold 14042–14051 | 44.052 | 50.45 | 0.87330 | 0.8999 | 20.5985 | 20.342 | 10 | 25.39 | 34.65 | 0.9242 |
| h42_warm | h42 | Warm 14042–14051 | 44.052 | 50.76 | 0.86785 | 0.8730 | 20.5690 | 20.012 | 10 | 25.34 | 37.46 | 0.9228 |
| h43 | h41 | steps 42000000 | 42.074 | 50.76 | 0.82890 | 0.8596 | 20.5295 | 20.223 | 10 | 25.56 | 34.50 | 0.8855 |
| h43_cold | h43 | Cold 15042–15051 | 42.074 | 48.75 | 0.86310 | 0.8951 | 20.3905 | 20.201 | 10 | 26.35 | 37.36 | 0.9172 |
| h43_warm | h43 | Warm 15042–15051 | 42.074 | 48.67 | 0.86440 | 0.8888 | 20.5100 | -0.898 | 9 | 28.80 | 35.39 | 0.9178 |
| h44 | h42 | num-envs 3584 | 44.040 | 49.36 | 0.89225 | 0.9129 | 20.6545 | 20.365 | 10 | 22.02 | 34.15 | 0.9459 |
| h44_cold | h44 | Cold 16042–16051 | 44.040 | 48.99 | 0.89905 | 0.9393 | 20.6805 | 20.375 | 10 | 25.16 | 34.88 | 0.9487 |
| h44_warm | h44 | Warm 16042–16051 | 44.040 | 47.72 | 0.92290 | 0.9307 | 20.6405 | -0.910 | 9 | 25.20 | 32.34 | 0.9773 |
| h45 | h42 | lr 0.01 | 44.052 | 49.42 | 0.89140 | 0.9605 | 20.5550 | 20.215 | 10 | 26.13 | 34.19 | 0.9455 |
| h45_cold | h45 | Cold 17042–17051 | 44.052 | 49.88 | 0.88320 | 0.9004 | 20.5370 | 20.082 | 10 | 24.15 | 34.38 | 0.9357 |
| h45_warm | h45 | Warm 17042–17051 | 44.052 | 48.74 | 0.90385 | 0.9154 | 20.5820 | 20.158 | 10 | 25.57 | 37.42 | 0.9595 |
| h46 | h45 | steps 41000000 | 41.011 | 47.35 | 0.86610 | 1.0409 | 20.3145 | 8.021 | 8 | 28.06 | 35.39 | 0.9329 |
| h47 | h41 | lr 0.01 | 44.040 | 49.75 | 0.88515 | 1.0572 | 20.5280 | 8.529 | 8 | 24.87 | 33.62 | 0.9459 |
| h48 | h45 | MP_CPU_SHARE=0.35 | 44.052 | 48.34 | 0.91135 | 0.9230 | 20.5535 | 20.381 | 10 | 26.13 | 30.92 | 0.9720 |
| h48_cold | h48 | Cold 18042–18051 | 44.052 | 48.65 | 0.90555 | 0.9272 | 20.5765 | 20.303 | 10 | 26.36 | 35.67 | 0.9614 |
| h48_warm | h48 | Warm 18042–18051 | 44.052 | 47.58 | 0.92585 | 0.9478 | 20.6300 | 20.383 | 10 | 27.83 | 33.64 | 0.9865 |
| h49 | h48 | MP_CPU_SHARE=0.39 | 44.052 | 50.03 | 0.88045 | 0.8995 | 20.4025 | 20.178 | 10 | 23.13 | 33.68 | 0.9398 |
| h49_cold | h49 | Cold 19042–19051 | 44.052 | 50.01 | 0.88085 | 0.8945 | 20.5715 | 20.201 | 10 | 25.99 | 34.42 | 0.9367 |
| h49_warm | h49 | Warm 19042–19051 | 44.052 | 48.66 | 0.90535 | 0.9297 | 20.5475 | 20.225 | 10 | 24.84 | 33.55 | 0.9644 |
