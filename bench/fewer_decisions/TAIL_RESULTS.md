# FourRooms 400k final test failed

**FAIL.** On 20,000 fresh pairs, the weakest 400k policy won 72 of 100
games. The floor was 90. Stock also failed the floor, with one policy at
zero. Applying the floor only to the 400k recipe would still give **FAIL**.

Stock remains the default. The optional 400k recipe was tuned on FourRooms.
It makes new policies walk forward more often by initializing the trainable
Forward bias to +1.5. All seven actions remain available. Both arms receive
the goal position. The paired study did not measure untrained scores.
These are task-specific quality results, with no speed or release claim.

## Final comparison

One attempt on seeds **3,830,000,001 through 3,830,020,000** using the
[registered source](https://github.com/New1Direction/metalpuffer/commit/43319795b0d25906acefdddc62079f963aac07ff)
on a base Apple M4 Mac mini with 16 GB. The recipes used the same evaluation
games for each seed, in eight blocks of 2,500 pairs. No retries or replacements.

| Measure | Stock | Optional 400k |
|---|---:|---:|
| Training decisions per policy | 1,000,000 | 400,000 |
| Optimizer updates per policy | 1,954 | 782 |
| Policies | 20,000 | 20,000 |
| At least 95 wins | 19,989 (99.945%) | 19,998 (99.990%) |
| Below 95 | 11 | 2 |
| Below 90 | 1 | 1 |
| Below 50 | 1 | 0 |
| Minimum wins | 0 | 72 |
| Games won | 1,998,610 (99.9305%) | 1,999,614 (99.9807%) |
| Mean return | 0.8175701732 | 0.8210985403 |
| Games verified in Farama | 2,000,000 | 2,000,000 |
| Decisions replayed | 40,524,517 | 39,751,591 |
| Distinct weight sets | 20,000 | 20,000 |
| Distinct optimizer states | 20,000 | 20,000 |
| Distinct level streams | 320,000 | 320,000 |

The [registered rules](TAIL.md) required at least 99% of policies in
**each** arm to win 95 games, and no more misses under 95 in the optional
arm than in stock. Both checks passed. The paired bootstrap used 20,000
resamples of whole seed pairs with seed 20261225.

| Paired metric | Estimate | 95% interval | Required lower bound |
|---|---:|---:|---:|
| Ratio of mean returns, optional / stock | 1.004316 | 1.004104 to 1.004537 | 0.98 |
| Win rate, optional minus stock, percentage points | +0.050200 | +0.040449 to +0.063650 | −2 |

Both intervals cleared their thresholds. Farama MiniGrid at
`08893dfd47d358fe3395bd4fd3009bb40694828f` agreed on all 4,000,000 games
and 80,276,108 decisions. The two minimum scores failed the remaining rule.
Swap exceeded the quiet-machine ceiling. The [machine record](results/tail/final/result.json)
includes exact values and elapsed time.

### Every pair with a miss

| Seed | Stock wins | Optional wins |
|---|---:|---:|
| 3830003341 | 100 | 72 |
| 3830004867 | 93 | 100 |
| 3830005072 | 0 | 100 |
| 3830008956 | 93 | 100 |
| 3830009524 | 91 | 100 |
| 3830009594 | 94 | 100 |
| 3830009724 | 94 | 100 |
| 3830010449 | 93 | 100 |
| 3830011474 | 94 | 100 |
| 3830013605 | 100 | 91 |
| 3830017545 | 94 | 100 |
| 3830018268 | 94 | 100 |
| 3830019215 | 90 | 100 |

The 72-win policy reached 5,455 goals in 8,085 training games. The 91-win
policy reached 3,544 in 6,539. The zero-win stock policy reached four in
10,000. These totals alone cannot locate the first bad rollout.

## Development and stock check

[Development](DEVELOPMENT.md) failed because five stock policies fell below
90. The optional recipe had a minimum of 90 and one miss below 95 against
eight for stock. After that result and before claiming the final seeds, the
[eligibility amendment](tail-final.json) removed the stock minimum from
the decision about whether to test the candidate. The original development
failure stands. The final floor applied to both arms as written.

After the final run, a clean build of main at `b2ac0985` reproduced the
weight digests of [all 505 stock controls](results/tail/stock-audit/weight-check.csv).
These were the five development outliers and the first 500 controls from
the [earlier study](INTEGRATION.md). The [weight check](results/tail/stock-audit/result.json)
used no final seeds and scored no games.

## Use and audit

- `make reproduce-fourrooms` runs stock. `make reproduce-fourrooms-400k`
  opts into the +1.5 version. The earlier 400k settings remain in the
  historical study. Each standalone run reports its untrained score.
  The standalone learning check cannot certify the paired test.
- `python3 bench/fewer_decisions/audit_tail.py` with NumPy checks the
  [final rows](results/tail/final/policies.csv.gz), [plan](results/tail/final/plan.json),
  [replay records](results/tail/final/events.jsonl) and corresponding
  [development files](results/tail/development/). It recomputes both decisions
  without launching the trainer or reusing seeds. Recorded replay counts
  and tape hashes are included. The game tapes remain local.
