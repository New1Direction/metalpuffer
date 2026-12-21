# Extension of the host scoring diagnostic

The [five-policy probe](HOST_SCORES.md) found four changed game records
including three changed scores across 160 paired games. The short prefix
is enough to disprove universal portability. It cannot estimate the impact
on a complete 1,024-game mean. This follow-up expands **all three** v2
confirmation probes to their original full final evaluation population.
The two reader tests remain at their original 32 games.

Freeze this extension before the expanded run. Use seed 241031 and the
original A, B and H final checkpoint files with evaluation seed 7241031.
Exactly 1,024 episodes per policy and variant, one per lane, with the same
36,000-decision cap and scoring procedure. Run the unmodified four-lane
[evaluator worker](../native/shard.c) with four workers and compare every
outcome with the already archived M4 episodes. Run both native glibc and
the environment-only host math control for every arm. Require the first
32 lanes to reproduce the earlier unsplit probes. Preserve discrepancies
and any probe failures. Report changed scores, changed full rows, points
and mean point differences. Do not count the first 32 lanes twice.

The three selected policies come from one training seed. These diagnostics
cannot estimate a distribution over training seeds, supply a physical GPU
comparison, qualify any benchmark, replace any endpoint, assess the 2%
non-inferiority margin or rank systems. Guest times have no interpretation.
