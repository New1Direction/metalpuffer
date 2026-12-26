# Integration check for the CPU trainer and the current Metal kernels

## Question

Do both Breakout recipes still learn, and does the independent scorer agree
with the saved games after the trainer and kernel changes?

Earlier work used the original Breakout and FourRooms seed blocks on another
revision. The CPU run missed its restart, swap and open application conditions.
Keep the [CPU study](../cpu_breakout/PLAN.md) and [GPU study](PLAN.md) intact.
This check uses different seeds for functional verification only. Timing
on a working Mac cannot qualify a number for the README. A performance claim
still requires the machine conditions, release revision and review in the
[benchmark rules](../../BENCHMARK_RULES.md).

## Commands

Run the following from a clean checkout on Apple silicon. The launchers
record times automatically. Use the learning and correctness criteria below
for this check.

```bash
make reproduce REPRO_SEED=48200000
make reproduce-cpu REPRO_SEED=48300000
make reproduce-fourrooms REPRO_SEED=48400001
```

Each Breakout command reports its starting seed separately, followed by
the next 30 seeds in order. The first launch must complete. At least 27
of the 30 policies must average 700 points over 1,024 games. Every policy
checked by the original scorer must give the same games. Keep a failed
launch in the count. Do not replace a seed or retry a failed launch.

FourRooms runs ten consecutive groups of 2,048 policies, starting with
seed 48400001. Every group must win at least 99% of its final games.
Use [farama.py](farama.py) on the final group. Any disagreement or
failed group fails the check. The [environment setup](../learners/ENVIRONMENTS.md)
gives the reference revision and dependencies.

There is no speed comparison or winning device. Report a failed check with
its original seed and logs. Keep any investigation separate from this block.
