# Plan: rerun the CPU-only Breakout result from a clean checkout

Written and committed before any of these seeds was run. The rules are in
[BENCHMARK_RULES.md](../../BENCHMARK_RULES.md). Changes after the first run go
under Amendments and need fresh seeds.

**Question.** Does the published copy of the trainer, built from this repository
with one command, repeat the [100-pair test](../breakout_final/README.md)?

| Item | Choice |
|---|---|
| Command | `make reproduce-cpu`, on a clean checkout |
| Game | PufferLib 5.0 Breakout at `64e4570`, the C code in `bench/cross-platform/reference` |
| Recipe | The one from the test. The trainer refuses any other settings |
| Target | Mean raw score of at least 700 over 1,024 games |
| Scorer | `bench/cpu_breakout/scorer`. The original single-process scorer replays the first policy |
| Clocks | Launch to trainer exit, and launch to scored file. Compiling is outside both |
| Seeds | 290001 to 290030. Seed 290000 is the first launch after the build and is reported alone |
| Order | Seed order, one at a time, no retries |
| Machine | The Mac mini from the test, restarted within a day, no swap in use, nothing else open |

**Reporting.** Show the median, the worst run and how many reached 700. A crash,
timeout or invalid run counts as a failure.

**Rule.** For each number we publish the worse of the 100-pair test and this
rerun: the slower time, the lower score and the lower pass rate.

**What would prove us wrong.** Fewer than 27 of 30 policies reach 700, the
original scorer finds different games, or the median time through scoring is
500 ms or more. Any of these keeps the number out of the README until the cause
is found.

**Checked before this plan.** On the 30 development seeds of the setup study, the
published copy made byte-identical networks with the same scores as the version
in the test.

## Amendments

None.
