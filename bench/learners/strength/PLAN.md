# Does the lower Duel training Elo carry over to direct play?

This is the historical protocol for the completed study. The measured build
ID below is local. See [builds](../EVIDENCE.md#builds) for the equivalent
source revision used in [reproduction](README.md). The [later proposal](POST_PLAN.md)
was cancelled.

## Reason for a follow-up

In the [release pairs](../REGRESSIONS.md) the shipping rate and
final-return checks passed on both games. Median Duel Elo was 1,858.5
in the original and 1,774.5 in the feature build. Each adaptive run
creates its own league. [Its Elo](../../../src/ppo.mm) depends on the
sampled opponents and all their previous results. Those checkpoints
were never exported. The separate fixed-assignment diagnostic can
test identical execution, but cannot measure relative playing strength
with adaptive assignments. It is still running at the time of this plan.

Use new training seeds. Keep the release table and report this
post-hoc investigation separately, including failures. The experimental
unit below is one pair of independent training launches. No result
from a MiniGrid task enters this study.

## Direct play

* Compare the uninstrumented programs at
  `b97b089bbee59b11b5aac650b93e522a0a3711f9` and
  `3d651f9492727d4fc712bfc4d81ac2e902e1dc62`. Use the isolated
  [shipping builds](../duel_control.py). Verify the source manifests,
  command, executable digests and unchanged scenario before launching.
  Use no other machine. Do not compare training speed in this experiment.
* Use configuration B from [bench.sh](../../bench.sh) with only the
  seed, JSON log and final checkpoint output added. Preserve default
  FlashPPO adaptive CPU work and native self-play. A complete run has
  2,289 iterations and 300,023,808 two-player steps. Set
  `MP_NO_PSO_CACHE=1`. Require all metrics finite and zero reported
  numerical failures. Keep the final policy, never the best.
* Use the [existing stochastic referee](../../logs/h2h-b48/tools/h2h_eval.py)
  with the original executable, 4,096 agents and 81,920 games per seat
  order. Its [Duel scenario](../../logs/h2h-b48/tools/gpu_duel_arena_eval.metal)
  differs only in two reported telemetry channels. Each pair plays
  twice with the same evaluation seed, training seed plus 9,000,000.
  Use wins plus half the draws. The score for the feature is half the
  sum of its first-seat score and one minus its opponent's first-seat
  score. Count both seat orders. Use the existing three-decimal scores.
  The GPU may report the last few episodes in a different order across
  repetitions. Neither exact repeated scores nor deterministic training
  is assumed here.
* One setup pair on seed 277000, control first in training and the first
  seat, excluded from inference. For 2,048 new pairs use seeds 277001
  through 279048. Shuffle seeds with Python Random(27709811). Using the
  same generator in sequence, shuffle all four combinations of first
  training build and first seat-zero build, repeated 512 times. Initial
  combination order is the Cartesian product of (original, feature)
  with itself. Serialize launches and play both orders immediately
  after each training pair. Record the actual order and timestamps.
  No early stopping by score. No retries or substitutions. One failed
  command, missing observation or timeout makes the full comparison
  inconclusive. Allow 600 seconds to train and 120 to play one order.
* Retain all native checkpoints, complete process output, calls, hashes
  and game summaries. Check every training log row on collection and
  preserve each log's SHA-256, row count and final metrics. Intermediate
  JSON training rows are scratch data. Only direct play, terminal
  measurements and console output enter the report. Keep previous
  timed execution and fixed-assignment archives intact.

## Decision and sample size

The primary effect is feature minus original score, in percentage
points, averaged over paired training seeds. Zero means equal points.
Use 20,000 percentile bootstrap replicates of whole training pairs
with NumPy PCG64 seed 27709812. Report the two-sided 95% interval.
For non-inferiority the lower endpoint, **minus 0.10 points** for
worst-case three-decimal rounding of both scores, must reach −2
points. This equals a feature mean score of at least 49% at the
bound before the rounding allowance. Report an adverse result if the
upper endpoint plus 0.10 is below −2 points. Otherwise report the
unresolved case as inconclusive. Report both tails. Do not infer
equality from a test for a nonzero effect.

For planning only, in the [older, unrelated FL vs A0 study](../../logs/h2h-b48/matched.csv)
the 48 stochastic seat-averaged feature scores had sample SD 0.12053.
Twice this, or 24.11 points, estimates the SD of the difference. With
2,048 pairs the normal approximation gives a half-width of about 1.04
points and about 95% probability of clearing the lower bound at a true
zero difference. Those scores play no role in the estimates. Report
point summaries of training Elo, return, seat scores and the two
training orders as secondary descriptions only. The direct comparison
is specific to these policies and this game. There is no claim about
strength against a whole population of opponents.
