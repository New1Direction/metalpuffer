# Audit trail for the frozen study

## December 20, 2026 at 21:39 UTC · deferred CPU completion

The original plan (8f46f65) requires all training work to remain inside the
synchronized intervals. Source review identified a harness error. In
[the MinGRU co-training path](../../src/ppo.mm#L2166), the first minibatch
can delegate some sequences to a six-thread CPU worker. That job starts
when the last Metal command finishes, and its result is consumed by a later
update. Waiting for that Metal command and the queue alone lets the CPU
finish during the checkpoint pause. The absolute timing bias is unknown.
The full application clock already included this work.

We stopped the first confirmation block on discovering the issue, before
analyzing any confirmation scores. Under the protocol's systematic-bug
rule we excluded **the whole attempt**, including unaffected configurations.
[Original inputs and evidence](raw/invalidated/v1/) include all 15 smoke
jobs, 12 tuning jobs, 36 completed confirmation jobs, and the partial files
from the interrupted 37th job. No thermal run had begun. The original
selection has no role in the second selection. There is no pooled estimate.

The benchmark-only worker now publishes its last completed lagged job ID
with release semantics. After the GPU fence (event G), the trainer waits
with acquire semantics before the training interval can close (event C).
The G to C interval is included even if the job had finished already.
The terminal iteration consumes pending work and cannot schedule another
lagged job. A has no CPU gradient share. This changes the observer only.
The full timing protocol applies to both devices. The CUDA instrumented
build fences all streams.

Repeat every smoke and tuning job, using the same candidates, budgets,
seeds, ranking rule and no additional search. To preserve genuinely unseen
confirmation observations, advance **both** systems by exactly one complete
30-seed cohort, to 241031–241060. Apply the original shuffle and evaluation
seed offset. No original confirmation seed is eligible, even if never run.
The same thermal seeds remain reserved. All thresholds, evaluation rules,
test tolerances, and analysis choices are unchanged. Version 2 records
only the cohort increment and the new protocol version.
