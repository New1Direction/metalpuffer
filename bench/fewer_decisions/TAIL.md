# FourRooms development and confirmation rules

The question is whether a one-parameter change to the 400,000-decision
recipe keeps the quality of stock training across new policies and avoids
severe individual failures. This is a local quality study on a base M4
Mac mini with 16 GB. Elapsed time cannot determine the verdict.

## Intervention

Keep the exact shorter recipe in `locked.py` and initialize only the
Forward output bias to **1.5** with `--action-bias 0,0,1.5,0,0,0,0`.
This changes the initial odds of Forward by a factor of about 4.48 against
each other action. All seven actions remain available. The first
optimizer step can change the bias. No action rules, reward shaping,
additional samples or seed-dependent treatment are used.

For one policy, print the complete trainer command from the repository
root with `python3 bench/fewer_decisions/repaired.py --seed 42`.
The stock default and both historical studies stay unchanged.

## Selection and data separation

The archived outcomes identify a diagnostic cohort only. Each diagnostic
run disables evaluation. Training telemetry is read at rollout boundaries.
Use the first 64 rollouts to flag slow progress (fewer than 100 goals in
65,536 decisions), and measure late training success over the last 32
rollouts, including the last partial rollout. Neither statistic is a
100-game evaluation.

The unselected training-only comparison uses 3,810,000,001 through
3,810,020,000. It crosses stock and shorter settings with 400,000 and
1,000,000 decisions and tests each intervention separately. The duration
also sets the learning rate decay horizon. Select using training data alone.

The two values tested separately were +1.5 and +2.0. Require at least
95% late training success on all 18 original shorter misses, no diagnostic
policy below 90%, and no more than 2% loss of mean late return on the
234 healthy controls. On the training-only block require no policy below
90%, no more below 95% than stock at 1M and at least 98% of the mean
late return of stock and of the original shorter arm. Prefer fewer misses
below 95%, then fewer slow starts, then the smaller bias. Only +1.5
qualified. The development check can veto this choice. Do not tune on
its evaluation games.

## Decision rule fixed before the development check

Use the pinned Farama setup from [the environment guide](../learners/ENVIRONMENTS.md).
The exact disjoint blocks are recorded in `tail-development.json` and, only
after a pass, `tail-final.json`. Claim each block in the shared ledger
before adding it to Git. Commit its declaration before registration.

1. Run **10,000** new development pairs. Only a full pass using the rules
   below qualifies the unchanged candidate for **20,000** new final pairs.
   Require enough time to finish the entire final run before starting.
2. Train the two recipes on the same contiguous seed list. Stock gets
   1,000,000 decisions and the candidate gets 400,000. Both use 16 lanes,
   a 64-step horizon, two epochs, the relative goal-aware encoder, a
   32-unit hidden layer and the same 100 evaluation episodes per seed.
   Train in blocks of 2,500 policies per arm to bound memory and temporary
   storage. Alternate which arm goes first by block, starting with stock.
   Aggregate every pair before computing the verdict.
3. No policy in either arm may win fewer than 90 of 100 games. Count a
   miss as strictly fewer than 95. The candidate may have at most as many
   misses as stock. At least 99% in **each** arm must win at least 95.
4. Apply the unchanged paired bootstrap in `bench/substrate/confirm.py`
   to all seed pairs. Use 20,000 resamples, seed 20261225, with
   percentile endpoints 2.5 and 97.5. The lower bound of the ratio of
   mean returns (candidate / stock) must reach 0.98. The lower bound of
   candidate minus stock win rate must reach −2 percentage points.
5. Verify distinct weights, optimizer states and random streams per arm.
   Reload every trained checkpoint and independently replay **every**
   scored game in Farama MiniGrid at revision
   `08893dfd47d358fe3395bd4fd3009bb40694828f`. Require exact agreement on
   the action replay, episode boundary, final pose, inventory, reward,
   outcomes and per-policy game digest. Save both arms' tapes and launch
   records. Release temporary checkpoints after verification.
6. A launch fault, interruption, replay discrepancy, missing pair or
   missed threshold fails the attempt. Consume the block before any
   training. No retries, replacement policies, early stopping, score-based
   choices or post-test changes to the candidate or protocols. Never base a verdict on a partial run.

## Running a declared block

Build with `make -j4 metalpuffer` and `bash bench/learners/reference/build.sh`.
Use the pinned Python environment and set `PYTHONPATH` to the upstream
checkout. Set `PHASE` to `development` or `final`, `FIRST` to the declared
first seed and `OUT` to a new directory on a volume with at least 2.5 GB
free. Registration records the executable, protocol, recipe, verifier
and environment. The shared ledger refuses to start the same block twice.

```sh
python -B bench/fewer_decisions/paired_tail.py register "$PHASE" --first "$FIRST"
python -B bench/fewer_decisions/paired_tail.py run "$PHASE" --first "$FIRST" --out "$OUT"
```
