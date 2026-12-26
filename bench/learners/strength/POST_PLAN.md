# Duel Arena investigation on the corrected release

The [fixed assignments](../POST_PROFILE.md#fixed-duel-assignments) matched in all
96 comparisons. At the owner's request the 2,048-pair adaptive study was
cancelled before it started. Its setup pair did not run. The proposal below
records what was cancelled.

## Trigger and scope

The [post-profile comparison](../POST_PROFILE.md) found a
drop in median Duel final return from 0.0325 to 0.0305, and median
Elo fell from 1,859 to 1,803. The observed return failed the unchanged
no-decrease check. Keep that result regardless of either diagnostic.
The timed pairs did not save checkpoints. Their policies cannot be
compared retrospectively. The [earlier direct results](RESULTS.md)
concern the previous binary. Do not reuse them as a release test.

Compare the [original](https://github.com/New1Direction/metalpuffer/tree/b97b089bbee59b11b5aac650b93e522a0a3711f9)
and [corrected feature](../EVIDENCE.md#builds) (rebuild at `4c8cc820d72ba9fa07822d323985ab2cd5c8f81c`).
Require the SHA-256 digests of both shipping executables to match
the archived timing jobs. Keep the [GPU profiler](../PROFILE.md) off.
No further selection, stopping based on results, retries, omissions
or change to the gates. Keep every failure. A missing pair makes the
corresponding study incomplete.

## Fixed assignments

Apply the original [bidirectional diagnostic](../../flash_regression/PLAN.md#reproducible-duel-diagnostic)
to **all 48 shipping seeds** 274001–274048. Use 274000 for setup
in both directions. Shuffle seeds with Python Random(610304), then
shuffle 24 copies of (original, feature) flattened into an order list
with the same generator. For each seed, record the first build's
assignments, reproduce them on its counterpart and then reverse roles.
Training has 2,289 iterations. Check all 96 comparisons for identical
weights, model exports, training metrics outside timings and the rolling
return, unordered events, training Elo and 1,024-game native stochastic
evaluation. Report the rolling window in actual and matched order.
This tests execution for a fixed schedule on the same seeds. It cannot
recover the adaptive decisions of the shipping launches.

## Adaptive matches (cancelled before setup)

Apply the [earlier direct-play protocol and decision rule](PLAN.md)
to the two listed shipping binaries with **fresh training seeds**
280001–282048, plus 280000 for setup. Use the same randomization
procedure and constants 27709811 and 27709812 for the schedule and
bootstrap, respectively. All four order combinations must occur 512
times each. Capture both final policies and play 81,920 games in each
seat order per pair with the original stochastic referee. The evaluation
seed is the training seed plus 9,000,000. Retain all the earlier
timeouts and rules on failed runs. Pause requests can delay the start
of a new pair. No timing result from these matches enters a speed claim.

Require the lower two-sided 95% bootstrap endpoint for feature minus
original points, less 0.10 percentage points for rounding, to reach
−2 percentage points. If the upper bound plus 0.10 falls below −2,
report adverse evidence. Otherwise report an inconclusive comparison
when the lower-bound check fails. Use 20,000 resamples of whole matched
training pairs. Keep the older experiment separate.

## Reproducing the fixed assignments

Use the same base M4, build toolchain, Python and NumPy as in
[the earlier match instructions](README.md). The following reads
the equivalent source revisions in this branch and writes only to new output paths.

```bash
set -euo pipefail
B=bench/learners
D=$(mktemp -d)
W=$D/duel
python "$B/duel_control.py" build "$W" --post-profile
python - "$W/evidence/build-shipping" <<'PY'
from pathlib import Path
import json, sys
expected = {
    "before": "6d337722ca2fff8c836c16b36482e2b8f4d8645054f6ffec1d280833c7953448",
    "after": "6e37b7d09b9ac5e7c23fc1238f49d48197476e9c69238905f48fa7f3f93c01b5",
}
for side, digest in expected.items():
    new = json.loads((Path(sys.argv[1])/(side+".json")).read_text())
    if new["binary"] != digest:
        raise ValueError("Local build differs from shipping record")
PY
python "$B/duel_control.py" setup "$W" --post-profile
caffeinate -ims python "$B/duel_control.py" run "$W" --post-profile
python "$B/duel_control.py" audit "$W" --post-profile
```
