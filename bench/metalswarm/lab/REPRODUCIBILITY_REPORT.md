# Reproducibility report

<!-- Written by `lab.py report` from the journal. Edit the journal's inputs, not this file. -->

## What was measured, and where

- Intel(R) Xeon(R) Processor @ 2.80GHz, linux-x86_64, 4 CPUs, 16 GB, Ubuntu clang version 18.1.3 (1ubuntu1). Not the target.

**No M4 has run this laboratory.** Every number below describes the machines above. The Metal, Neural Engine and SME programs have never executed.

## The instrument

- Evaluator `d81214118d5e2f68`, 26 locked files.
- 127 launches, 0 disturbed by other programs and left out of the timing, 0 failed.
- 6 experiments ran under the earlier evaluator `00901eef415f9f9b`, at commit `28190fca`.
- Speedups are understated. Every timed batch also pays for waking the benchmark process, 0.15 to 0.2 ms on the Linux machine, and in the matrix experiments about 0.8 ms more for writing fresh output, out of some 4 ms. Both arms pay the same, so the ratio is pulled toward 1. This can hide a real gain and cannot make a slower kernel look faster. The protocol says the round trip takes some 10 us. That is wrong on this machine.
- A/A control on Intel(R) Xeon(R) Processor @ 2.80GHz, linux-x86_64, 2026-12-25: passed. Two copies of one kernel differ by a factor between 0.9971 and 1.0071, limit 3%.

## Repeats

The repeat uses separate driver, statistics and reference code, and new seeds. It shares the compiler call, the sandbox and the C host program.

| Experiment | First | Repeat | Outcome |
|---|---|---|---|
| `E0002-gemm-wide-vectors` | 1.279 [1.271, 1.287] | 1.304 [1.284, 1.327] | confirmed |
| `E0003-cpu-read-in-cache` | 7.279 [7.215, 7.344] | 7.343 [7.230, 7.457] | confirmed |

3 refuted or inconclusive verdicts were recomputed from their raw launches with different statistics, and agreed. They were not measured again.

## Every experiment

| Experiment | Stage | Verdict | Level | Seed commitment | Raw record |
|---|---|---|---:|---|---|
| `E0001-gemm-fixed-shape` | explore | observed | – | `680eef23887e` | 12 files |
| `E0002-gemm-wide-vectors` | confirm | supported | 0.022 | `5515954637a7` | 27 files |
| `E0003-cpu-read-in-cache` | confirm | supported | 0.014 | `cecede57f4d2` | 16 files |
| `E0004-dot-compensated` | confirm | refuted | 0.011 | `3c191bba23ed` | 24 files |
| `E0005-gemm-wide-eight-rows` | confirm | refuted | 0.0071 | `6c7cbf50feae` | 24 files |
| `E0006-dot-float32-lanes` | confirm | refuted | 0.005 | `f16c1c994e59` | 24 files |

## Benchmark suites

### Metal dispatch and synchronization

Not measured: metal_dispatch needs Metal.

### GPU, Neural Engine and CPU matrix unit at once

Not measured: concurrent needs Metal.

### Shape-specialized matrix products

Times the BLAS speed, Intel(R) Xeon(R) Processor @ 2.80GHz, linux-x86_64, 2026-12-25.

| Point | Median | Range |
|---|---:|---|
| fixed shape | 0.8332 | 0.8284 to 0.8381 |
| full-width vectors | 1.272 | 1.264 to 1.281 |
| eight rows | 1.192 | 1.179 to 1.204 |
| SME outer product | needs a CPU with SME | |

### Shader register pressure

Not measured: occupancy needs Metal.

### CPU read bandwidth by working set, one thread

GB/s, Intel(R) Xeon(R) Processor @ 2.80GHz, linux-x86_64, 2026-12-25.

| Point | Median | Range |
|---|---:|---|
| 16 KiB | 189.6 | 173.8 to 194.3 |
| 64 KiB | 91.73 | 90.94 to 92.43 |
| 256 KiB | 90.47 | 87.66 to 93.15 |
| 1 MiB | 40.48 | 39.5 to 41.44 |
| 4 MiB | 25.06 | 24.56 to 28.96 |
| 16 MiB | 20.06 | 18.62 to 21.56 |
| 64 MiB | 11.96 | 11.7 to 12.15 |
| 256 MiB | 12.19 | 11.98 to 12.45 |

### GPU copy bandwidth by working set

Not measured: gpu_memory needs Metal.

### First GPU use of a new 64 MiB buffer

Not measured: gpu_memory needs Metal.

## Check it yourself

```bash
python3 bench/metalswarm/lab/lab.py verify
```

This rehashes every artifact, checks the journal's chain and that it extends the committed one, and recomputes every verdict from raw launches. Add an experiment's name to measure it again.
