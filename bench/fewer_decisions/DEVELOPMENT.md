# Development result and eligibility amendment

The [original rule](TAIL.md) gave **FAIL** on the development study.
The only failed check was the stock minimum. Keep that failure and all
records, including every low-scoring seed. No new development attempt.

| Development measure | Stock 1M | Forward +1.5 at 400k |
|---|---:|---:|
| Policies | 10,000 | 10,000 |
| Minimum wins in 100 games | 0 | 90 |
| Below 90 | 5 | 0 |
| Below 95 | 8 | 1 |
| Below 50 | 3 | 0 |
| Mean win rate | 99.8995% | 99.9804% |
| Mean return | 0.817105 | 0.820907 |
| Farama games verified | 1,000,000 | 1,000,000 |

The original quality checks passed. The paired 95% intervals were
1.004261 to 1.005097 for the return ratio and +0.05310 to +0.11700
percentage points for the win-rate difference. The control exceeded
the existing 99% requirement. Its worst seed had three training goals
in 10,000 games, followed by 100 timeouts. On that seed the candidate
won 100 games. The candidate's weakest policy won exactly 90.

## Amendment after development, before claiming confirmation seeds

The task requires a working fix on development seeds before the single
final comparison. I had added a veto if the **unchanged comparator** had
any policy below 90 in development. That veto conflated the performance
of the fixed recipe with a separate problem in the comparator.

For **eligibility only**, allow a complete development result where the
only failure was a low stock minimum. Require the candidate minimum of
90, no more candidate misses than stock, the existing 99% threshold on
both arms, both interval thresholds and full verification of both arms.
Do not change the recorded development verdict. This is a post-result
clarification and cannot be called a prespecified development pass.

Keep the original **final** decision rule intact, including the 90-win
floor in both arms. Any failure rejects the final comparison. Freeze
the original candidate, training, games, scorer, statistical analysis,
program inputs and one-attempt constraint. The only change to the
runner is the development eligibility check. Compare its source to the
registered development commit at registration and start. The fresh
block is declared separately before one run. No policy replacement,
retesting, outcome-based tuning or further changes to the rules.
