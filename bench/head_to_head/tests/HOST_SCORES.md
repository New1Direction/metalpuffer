# Cross-host CPU scoring control

This supplementary diagnostic was specified after detecting host-dependent
trajectory signatures and before running trained policies in the Linux guest.
It is separate from the frozen experiment. It cannot add, remove or qualify
a run, change an estimate, or supply an RTX observation.

Use the two historical reader fixtures on their original evaluation seed
210101 and the three M4 training arms' final exports for the lowest scheduled
confirmation seed 241031 on their original evaluation seed 7241031.
Retain lanes 0–31 for each policy, the entire population of the existing
reader controls. The three confirmation probes reuse a fixed prefix of
each previously scored 1,024-game final. Keep their full final scores in the
primary report. No power, inference speed or ranking is estimated here.

Run the original unsplit evaluator with the same maximum of 36,000 decisions,
draws and resets. Compare lane IDs, episode number, points, frames, decisions
and truncation to the corresponding M4 CPU rows. First use native x86-64
host arithmetic. Then redirect the environment sine and cosine to the
independent full-domain control while keeping CPU policy arithmetic native.
Keep both outcomes even if the number of discrepancies rises.

Independently compare CPU policy logits, carried states, greedy and
inverse-CDF actions on the archived 64 × 64 inference batch. Record
SHA-256 of traces, absolute errors, changed actions and the first numerical
difference. Test lane independence with the existing 7 vs 64 comparison.
Treat any divergent records as evidence against byte-for-byte portability.
A 32-game match does not establish portability for other policies or lanes.
