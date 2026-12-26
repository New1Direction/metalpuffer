# Boundary checks and fixed-input correction

Additional raw data is omitted. See the [evidence guide](../EVIDENCE.md).

These checks were added after the original studies. The original
engine under test had revision `740ce64`. The experiments protocol
commit added no engine changes. The archived inputs and two original
failures identify the exact failing
conditions. Each failure required a code change.

## Fixed inference inputs

The fixed-input control called the spatial encoder directly. With
`--item-memory` it omitted the extra channels, including the indication
that the agent starts empty-handed. The first KeyCorridor FP16 policy
failed its reset input comparison. This affected the isolated
fixed-input inference measurement on KeyCorridor in [the first scaling
campaign](../PERFORMANCE.md#separate-component-rates). It did not affect
training or evaluation, which computed these features in the ordinary
forward loop. Both auxiliary encoders now run from a fresh episodic
state for this control. [The test](../tests/fixed.py) checks the complete
first input and policy head against training. All 408 cases over four
tasks, two precisions, three learners and 17 lanes matched.

## Per-lane bounds

A 16-lane budget of 134,217,712 decisions fits when divided equally.
Adding a checkpoint at decision 1 forces an extra partial time row
and exceeds the reserved counter range. The older binary accepted
that schedule. The trainer now counts the maximum on any one lane
across all partial rollouts. Resume also checks actual persisted lane
counters. The same limit covers multi-round search. Only training
may write resumable snapshots. Allocation and reuse now initialize
persistent state explicitly, and padding gets a boundary flag before
recurrent replay.

## Large offsets

An RGB MultiRoom diagnostic requested ten policies, each with 256
environments, a 512-tick horizon and FP16 activations. The activation
buffer has 5,001,574,400 bytes. Policy ten starts at element
2,250,708,480, beyond the signed 32-bit limit. The original arithmetic
was unsafe for this shape. We widened the per-learner base index before
multiplication without attempting an invalid memory access on the older
build. In the new measurement, the last
policy's complete checkpoint matched a separate process after 257
decisions. Peak footprint was 5,216,518,744 bytes. System swap used
1,972.06 MiB before and after. This short diagnostic exercises
addressing. It is outside the scaling campaign.

Run from the repository root. The final command requires a device that
can allocate a single buffer of at least 5,001,574,400 bytes.

```bash
make metalpuffer
python3 bench/learners/tests/guardrails.py
python3 bench/learners/tests/fixed.py
python3 bench/learners/tests/guardrails.py --large
```
