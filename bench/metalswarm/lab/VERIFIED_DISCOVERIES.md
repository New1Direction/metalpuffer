# Verified discoveries

<!-- Written by `lab.py report` from the journal. Edit the journal's inputs, not this file. -->

A result is listed here only after a frozen plan, a passed test at its own level, and a separate confirmation on new seeds. Each one holds for the machine it names and for nothing else.

Speedups are understated. Every timed batch also pays for waking the benchmark process, 0.15 to 0.2 ms on the Linux machine, and in the matrix experiments about 0.8 ms more for writing fresh output, out of some 4 ms. Both arms pay the same, so the ratio is pulled toward 1. This can hide a real gain and cannot make a slower kernel look faster. The protocol says the round trip takes some 10 us. That is wrong on this machine.

## On the target, a MacBook Air with M4

None. No experiment has run on the target yet.

## On other machines

These prove that the laboratory works. **They are not evidence about Apple silicon.**

### Asking clang for full-width vectors makes the fixed-shape kernel faster than the platform BLAS at 16 by 118 by 32

`E0002-gemm-wide-vectors`, 2026-12-25, Intel(R) Xeon(R) Processor @ 2.80GHz, linux-x86_64, owner cmp-llvm

| | Speedup, 95% one-sided bounds | Launches |
|---|---|---:|
| Confirmatory test | 1.279 [1.271, 1.287] | 24 of 24 |
| Independent repeat by ver-reproduction | 1.304 [1.284, 1.327] | 24 |

- **Predicted:** At least 1.1 times as fast as the BLAS call. An unjournaled trial while the evaluator was being built gave 1.29.
- **Mechanism proposed:** On x86, clang lowers 512-bit vector code to pairs of 256-bit operations unless a function sets min_vector_width. That doubles the accumulators of a four by two block from 8 to 16 and issues twice the instructions. With the attribute the block keeps the 8 it was designed for. On arm64 the attribute is absent and this kernel is the plain fixed-shape one.
- **Test level:** 0.022 for test 1 on this kind of machine, p = 6.5e-24
- **First call:** 1.20 times the baseline's speed [0.99, 1.45]
- **Sustained:** 1.32 times as fast in the last third of sustained runs
- **Accuracy:** worst error 5 rounding units against 5.4 for the baseline
- **Limits:** A microbenchmark of one shape on one machine. It does not show that any training or inference run gets faster.
- **Reproduce:** the evaluator has changed since. `bundles/E0002-gemm-wide-vectors.tar.gz` holds the old one and says how to run it

### One core reads a 256 KiB working set at least twice as fast as a 64 MiB one

`E0003-cpu-read-in-cache`, 2026-12-25, Intel(R) Xeon(R) Processor @ 2.80GHz, linux-x86_64, owner mem-caches

| | Speedup, 95% one-sided bounds | Launches |
|---|---|---:|
| Confirmatory test | 7.279 [7.215, 7.344] | 16 of 16 |
| Independent repeat by ver-reproduction | 7.343 [7.230, 7.457] | 16 |

- **Predicted:** Reading 256 MiB in total is at least 2 times as fast from the small working set.
- **Mechanism proposed:** 256 KiB fits in a level-two cache on both machines, and 64 MiB fits in no cache on either. A single core streams from its cache at the width of its load ports and from memory at the rate its miss buffers allow.
- **Test level:** 0.014 for test 2 on this kind of machine, p = 5.2e-29
- **First call:** 17.93 times the baseline's speed [17.67, 18.20]
- **Limits:** A microbenchmark of one shape on one machine. It does not show that any training or inference run gets faster.
- **Reproduce:** the evaluator has changed since. `bundles/E0003-cpu-read-in-cache.tar.gz` holds the old one and says how to run it
