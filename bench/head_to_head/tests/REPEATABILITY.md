# Same-seed repeatability diagnostic

The clean setup reproduced the 31 training artifacts, the entire environment
replay and all three smoke checks for the four-layer FP32 workload. For the
12 hybrid smoke runs, final policy bytes differed across launches. Both
launches selected the same rollout path after the initial trial period.
This motivates a diagnostic of the training split. It does not reopen
the candidate search or alter the benchmark.

Freeze before the first diagnostic launch. Use all four hybrid architectures
on each of the three development seeds. For each job, run two repetitions
in every condition. Use 16 rollouts and identify the exported policy
at rollouts 7 and 16 by SHA-256. Record every comparison and all failures.
Fix the rollout path to the single encoder throughout, enable CPU split
debug logging for these diagnostics only, and vary only CPU share among
the three supported values below. Rotate the order in each block and
reverse it on the second repetition. Never load any initial weights.

| Setting | Meaning |
|---|---|
| auto | Original adaptive CPU share |
| 0.25 | Fixed fraction before tile rounding and caps |
| 0 | CPU training contribution disabled |

The endpoint is exact equality of exported policies **within** a condition
for identical seed and architecture. Report the number of unequal float
parameters and the largest absolute discrepancy. Inspect achieved CPU
shares from the native log. Do not infer an isolated mechanism when a
control changes multiple things. These jobs are excluded from all timing,
learning, energy, quality and selection claims. They use the existing
fenced binary without a score worker or any timing pipe.
