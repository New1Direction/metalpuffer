# Historical evaluator decomposition

This supplementary diagnostic studies the unresolved difference in
[the earlier comparison](../HISTORY.md#why-did-the-older-evaluator-check-fail).
It has no role in training, selection, physics qualification, evaluation
of the new cohorts, timing or quality inference. Use the two archived
weights from the 2026-12-16 test. No fitting. Run once in trial order
08, 10. Keep every attempted block. Retain the historical 5% failure.
No hypothesis test or fitted correction to that result is planned.

Use the same Mac, seed 900003 and **that study's** stock Metal environment,
which failed parity. Recover the original native evaluation code from
MetalPuffer `8f293a98a186a2971317e15b433c2a1950ef801d`. First build the original
executable and repeat its stochastic FP16 call with 64 lanes and a target
of 12,800 completed episodes. Store the results and compare with the
original rounded score, length and extrema. No conclusions about speed.

Build an observer from the same tree that also writes the three FP32
logits at the exact native categorical sampler and has shared I/O buffers.
Read each decision after GPU completion. Keep all original physics,
forward kernels, masks and recurrence. Record every completed game of
interest and cross-check score and decision counts against the unchanged
Metal episode log, including when several games terminate together.
Preserve the initial tick offset of each sequential game. A terminal
inside the frame skip can leave one or two simulated frames in the next
game before the network next acts. Retain the order returned by the
episode log for selecting the first 12,800 scores.

| Condition | Network | Lanes and games | Launch RNG | Action selection |
|---|---|---|---|---|
| Stock | GPU | First 12,800 across 64 | Lane + 1 | Native |
| Sequential | GPU | 64 lanes, through at least 200 each | Lane + 1 | Native |
| First | GPU | 4,096 lanes, first game each | Lane + 1 | Native |
| Held | GPU | 4,096 lanes, first game each | Evaluator | Native |
| Common | GPU | 4,096 lanes, first game each | Evaluator | Evaluator |
| Archived | CPU | 4,096 lanes, first game each | Evaluator | Evaluator |

Use the sequential run to report both the first 12,800 games and 200
per lane. Verify its first 64 trajectories against the first 64 of First.
Verify the 12,800-game readout against Stock at its printed precision.
If either comparison differs, report it. Differences can arise from
batch shape, reduction order or the tracing path. For the 4,096-game
blocks use the evaluator's 36,000-decision cap, keeping any truncated
score. Held and Common replace only the initial launch RNG word before
the first action. Common feeds the observed native logits to the exact
CPU inverse-CDF function with common double draws. Archived uses the
original paired CSV's native-physics column for each lane. No corrected
Metal math or alternate Breakout implementation enters these contrasts.

Compare means along the rows in the given order and calculate the paired
differences for the common 4,096 lanes. Keep the distribution of scores
for each starting tick in the 64-lane sequential block. Attribute no
causal effect to that grouping. The conditions form a single path, so
the arithmetic contrasts are order-dependent. They cannot separate
all interactions, prove equivalence, invalidate the earlier failure
or estimate any advantage for either training system.
