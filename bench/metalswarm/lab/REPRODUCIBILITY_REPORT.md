# Reproducibility report

<!-- Written by `lab.py report` from the journal. Edit the journal's inputs, not this file. -->

## What was measured, and where

- Intel(R) Xeon(R) Processor @ 2.80GHz, linux-x86_64, 4 CPUs, 16 GB, Ubuntu clang version 18.1.3 (1ubuntu1). Not the target.

**No M4 has run this laboratory.** Every number below describes the machines above. The Metal, Neural Engine and SME programs have never executed.

## The instrument

- Evaluator `1d65751c3b053861`, 26 locked files.
- 254 launches, 0 disturbed by other programs and left out of the timing, 0 failed.
- 6 experiments ran under the earlier evaluator `00901eef415f9f9b`, at commit `28190fca`.
- Each batch also pays for waking the benchmark process. The evaluator measures that with empty requests and takes the least of them out of both arms. Experiments whose plan names an older evaluator did not do this, and their speedups are understated by a few percent.
- A/A control on Intel(R) Xeon(R) Processor @ 2.80GHz, linux-x86_64, 2026-12-25: passed. Two copies of one kernel differ by a factor between 0.9971 and 1.0071, limit 3%.
- A/A control on Intel(R) Xeon(R) Processor @ 2.80GHz, linux-x86_64, 2026-12-25: passed. Two copies of one kernel differ by a factor between 0.9969 and 1.0065, limit 3%.

## Repeats

The repeat uses separate driver, statistics and reference code, and new seeds. It shares the compiler call, the sandbox and the C host program.

| Experiment | First | Repeat | Outcome |
|---|---|---|---|
| `E0002-gemm-wide-vectors` | 1.279 [1.271, 1.287] | 1.304 [1.284, 1.327] | confirmed |
| `E0003-cpu-read-in-cache` | 7.279 [7.215, 7.344] | 7.343 [7.230, 7.457] | confirmed |
| `E0008-gemm-wide-vectors` | 1.274 [1.266, 1.282] | 1.282 [1.271, 1.292] | confirmed |
| `E0009-cpu-read-in-cache` | 7.137 [7.030, 7.245] | 7.593 [7.483, 7.705] | confirmed |

6 refuted or inconclusive verdicts were recomputed from their raw launches with different statistics, and agreed. They were not measured again.

## Every experiment

| Experiment | Stage | Verdict | Level | Seed commitment | Raw record |
|---|---|---|---:|---|---|
| `E0001-gemm-fixed-shape` | explore | observed | – | `680eef23887e` | 12 files |
| `E0002-gemm-wide-vectors` | confirm | supported | 0.022 | `5515954637a7` | 27 files |
| `E0003-cpu-read-in-cache` | confirm | supported | 0.014 | `cecede57f4d2` | 16 files |
| `E0004-dot-compensated` | confirm | refuted | 0.011 | `3c191bba23ed` | 24 files |
| `E0005-gemm-wide-eight-rows` | confirm | refuted | 0.0071 | `6c7cbf50feae` | 24 files |
| `E0006-dot-float32-lanes` | confirm | refuted | 0.005 | `f16c1c994e59` | 24 files |
| `E0007-gemm-fixed-shape` | explore | observed | – | `fece1e836b6f` | 12 files |
| `E0008-gemm-wide-vectors` | confirm | supported | 0.0037 | `4a31145a93d7` | 27 files |
| `E0009-cpu-read-in-cache` | confirm | supported | 0.0039 | `02dae9c6c081` | 16 files |
| `E0010-dot-compensated` | confirm | refuted | 0.0039 | `4f3bda5afa16` | 24 files |
| `E0011-gemm-wide-eight-rows` | confirm | refuted | 0.0033 | `0cc96ca07072` | 24 files |
| `E0012-dot-float32-lanes` | confirm | refuted | 0.0027 | `64dec001ec50` | 24 files |

## Benchmark suites

### Metal dispatch and synchronization

Not measured: metal_dispatch needs Metal.

### GPU, Neural Engine and CPU matrix unit at once

Not measured: concurrent needs Metal.

### Shape-specialized matrix products

Times the BLAS speed, Intel(R) Xeon(R) Processor @ 2.80GHz, linux-x86_64, 2026-12-25.

| Point | Median | Range |
|---|---:|---|
| fixed shape | 0.8319 | 0.825 to 0.8389 |
| full-width vectors | 1.271 | 1.259 to 1.282 |
| eight rows | 1.222 | 1.206 to 1.239 |
| SME outer product | needs a CPU with SME | |

### Shader register pressure

Not measured: occupancy needs Metal.

### CPU read bandwidth by working set, one thread

GB/s, Intel(R) Xeon(R) Processor @ 2.80GHz, linux-x86_64, 2026-12-25.

| Point | Median | Range |
|---|---:|---|
| 16 KiB | 190.6 | 163.8 to 195.4 |
| 64 KiB | 89.88 | 83.9 to 92.81 |
| 256 KiB | 90.67 | 88.05 to 93.77 |
| 1 MiB | 68.79 | 65.79 to 69.23 |
| 4 MiB | 28.31 | 24.92 to 28.55 |
| 16 MiB | 20.66 | 19.17 to 21.32 |
| 64 MiB | 12.26 | 11.97 to 12.58 |
| 256 MiB | 12.44 | 11.53 to 12.77 |

### GPU copy bandwidth by working set

Not measured: gpu_memory needs Metal.

### First GPU use of a new 64 MiB buffer

Not measured: gpu_memory needs Metal.

## Check it yourself

```bash
python3 bench/metalswarm/lab/lab.py verify
```

This rehashes every artifact, checks the journal's chain and that it extends the committed one, and recomputes every verdict from raw launches. Add an experiment's name to measure it again.
