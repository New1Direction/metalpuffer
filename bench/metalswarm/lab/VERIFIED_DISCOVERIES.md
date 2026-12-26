# Verified discoveries

<!-- Written by `lab.py report` from the journal. Edit the journal's inputs, not this file. -->

A result is listed here only after a frozen plan, a passed test at its own level, and a separate confirmation on new seeds. Each one holds for the machine it names and for nothing else.

Each batch also pays for waking the benchmark process. The evaluator measures that with empty requests and takes the least of them out of both arms. Experiments whose plan names an older evaluator did not do this, and their speedups are understated by a few percent.

## On the target, a MacBook Air with M4

None. No experiment has run on the target yet.

## On other machines

These prove that the laboratory works. **They are not evidence about Apple silicon.**

### Asking clang for full-width vectors makes the fixed-shape kernel faster than the platform BLAS at 16 by 118 by 32

`E0008-gemm-wide-vectors`, 2026-12-25, Intel(R) Xeon(R) Processor @ 2.80GHz, linux-x86_64, owner cmp-llvm

| | Speedup, 95% one-sided bounds | Launches |
|---|---|---:|
| Confirmatory test | 1.274 [1.266, 1.282] | 24 of 24 |
| Independent repeat by ver-reproduction | 1.282 [1.271, 1.292] | 24 |

- **Predicted:** At least 1.1 times as fast as the BLAS call. An unjournaled trial while the evaluator was being built gave 1.29.
- **Mechanism proposed:** On x86, clang lowers 512-bit vector code to pairs of 256-bit operations unless a function sets min_vector_width. That doubles the accumulators of a four by two block from 8 to 16 and issues twice the instructions. With the attribute the block keeps the 8 it was designed for. On arm64 the attribute is absent and this kernel is the plain fixed-shape one.
- **Test level:** 0.0037 for test 6 on this kind of machine, p = 3.6e-23
- **First call:** 1.11 times the baseline's speed [1.01, 1.22]
- **Sustained:** 1.26 times as fast in the last third of sustained runs
- **Accuracy:** worst error 5.5 rounding units against 5.3 for the baseline
- **Limits:** A microbenchmark of one shape on one machine. It does not show that any training or inference run gets faster.
- **Reproduce:** `python3 bench/metalswarm/lab/lab.py verify E0008-gemm-wide-vectors`

### One core reads a 256 KiB working set at least twice as fast as a 64 MiB one

`E0009-cpu-read-in-cache`, 2026-12-25, Intel(R) Xeon(R) Processor @ 2.80GHz, linux-x86_64, owner mem-caches

| | Speedup, 95% one-sided bounds | Launches |
|---|---|---:|
| Confirmatory test | 7.137 [7.030, 7.245] | 16 of 16 |
| Independent repeat by ver-reproduction | 7.593 [7.483, 7.705] | 16 |

- **Predicted:** Reading 256 MiB in total is at least 2 times as fast from the small working set.
- **Mechanism proposed:** 256 KiB fits in a level-two cache on both machines, and 64 MiB fits in no cache on either. A single core streams from its cache at the width of its load ports and from memory at the rate its miss buffers allow.
- **Test level:** 0.0039 for test 7 on this kind of machine, p = 1.9e-25
- **First call:** 17.93 times the baseline's speed [17.56, 18.30]
- **Limits:** A microbenchmark of one shape on one machine. It does not show that any training or inference run gets faster.
- **Reproduce:** `python3 bench/metalswarm/lab/lab.py verify E0009-cpu-read-in-cache`
