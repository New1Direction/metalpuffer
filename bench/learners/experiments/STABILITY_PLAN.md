# Consecutive launches on the selected implementation

This is a separate repeatability and profiling study after kernel
selection. Preserve the [existing measurements](../PERFORMANCE.md),
the [locked quality checks](../QUALITY.md) and all task settings.
Selection of new kernels or settings is closed. Use the engine at
`f35677fa291cfd7ea32559963527c40673d2e333` (original local ID) with its
Makefile. The [reproduction](SUSTAINED.md#reproduction) uses the equivalent
public engine revision and verifies its source digest.

## What to measure

1. Repeat the [Empty-8 execution controls](../PERFORMANCE_PLAN.md)
   including all variants and repeats. Require all non-clock policy
   fields to match across versions, and between equivalent execution
   paths within a version. No learning claim from the faster single
   epoch control. With a single minibatch and no replay the policy
   ratio in that control is always one.
2. Profile the GPU stages of every task, also including all Empty-8
   variants. Use the previous 8,192 decisions per learner, 512 learners,
   full optimizer work and no evaluation, with a separate command
   buffer per measured dispatch. Check each previously profiled case
   against the original. Report isolated shares alongside the absolute
   elapsed times. Do not substitute their sum for synchronized training.
3. Run one uninterrupted series on each task, 20 launches on every
   task except for 50 on Empty-8, as in the original two-task timing
   design. Use fresh learner seeds for all 350 training launches.
   The first seed of repetition j on registry index i is
   11,000,001 + 30,000 × i + 512 × j. Each launch assigns 512 consecutive
   independent seeds to 512 models with 16 games per model and 1,000,000
   training decisions per model. Use the corresponding
   [registered recipe](../configs/confirm.json) with all original
   checkpoints and 100 evaluations per policy per checkpoint.

Run the path controls first. Profile all tasks in registry order.
Randomize the order of the 16 endurance series with Python Random
seed 11087701. Submit one command at a time on the base M4. Observe
the same 900-second per-command timeout as the earlier scaling test.
Keep every attempt, including slow or failed runs. A failed command,
a numerical fault, peak physical footprint of 8 GB or greater, or
observed critical system memory pressure ends the study.

## Analysis

Report medians, nearest-rank P95 and worst seconds separately for
synchronized training and for launch through exit. Report the number
of launches under the three timing milestones. The rate counts just
training decisions. Report the first and last ten rates, and compare
the last five with the preceding five. Keep thermal codes, memory
and PSTR coverage. Record system swap and pressure before and after
each endurance launch. These observations include other applications
and do not bound pressure between samples. Do not infer equilibrium
solely from elapsed time.

Show final success, zero-win counts and task-target attainment for
all trained policies. These are fresh descriptive checks without
individual training controls. They do not add pairs to the original
quality study. Timing samples in each series share an evolving
machine state. Treat their distribution as observed repeatability,
without an independence assumption or a cross-hardware claim.
