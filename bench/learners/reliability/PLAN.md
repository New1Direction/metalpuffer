# Can parallel Protein reduce RedBlueDoors failures?

This supplemental study follows the [first sustained timings](../experiments/STABILITY.md).
RedBlueDoors contributed 286 of 448 policies below their individual
1M win target and 232 of 314 policies with no wins. No other task had
as many misses. These observations motivate a new experiment with new
seeds. Preserve those results and all original recipes. Test whether
a change to optimization and width lowers the chance of failure on
this one game. Do not infer an effect on the other 15 tasks.

## Development and selection

Run independent Protein with 512 trials at once. Keep the original
[RedBlueDoors recipe](../configs/confirm.json), interaction initialization,
one million decisions, seven checkpoints and 100 held-out games at
each. The only allowed changes are hidden width (16 or 32 units),
learning rate (0.004, 0.006, 0.008, 0.010) and entropy coefficient
(0.02, 0.04, 0.08, 0.12). Include the original in this grid. No
parameter transfer, selection during training, halving, restart,
optimizer change or reward shaping. The two widths run together in
the same process with 256 learners and 4,096 active environments each.

Use 32 fresh processes and 512 development seeds, 15,000,001 to
15,000,512. Number the grid by the Cartesian product of rate, entropy
and width, last axis fastest. Assign trial slot i to setting i modulo
32. At offset j its seed index is (i + j) modulo 512. Shuffle all 32
offsets using Python Random seed 15001107. Every setting gets all 512
seeds, each once. Each launch uses all 512 seeds, each once. Validate
every shape, hyperparameter, training and optimizer count. Test the
generator on a separate full-budget process at offset zero with
seeds 15,010,001 to 15,010,512. Compare the first 32 pilot results
with one-policy processes, one per setting. Require identical recorded
weights, scores, gradient norms and other shared learning metrics at
every mark before proceeding. Report the pilot separately and never
use the pilot scores to choose a setting.

Select **one** different configuration. To qualify on the development
set it must win at least 70% and be within two percentage points of
the original mean success and within 2% of original mean return,
or better, at both 100K and 1M. Require fewer policies missing 70%
at 1M than the original. Among qualifiers prefer fewer 1M misses,
then fewer zero-win policies, greater mean return in the lowest
52, greater overall return and finally smaller grid index. If no
alternative qualifies, keep the original and report the failed screen.
Timing and the best individual seed play no part in selection.

## Confirmation after freezing the selection

Use 5,120 new pairs across ten 512-policy groups, starting at
15,100,001 + 512 × group index. Group numbers start at zero. Each
learner has 16 training games, its own optimizer and one million
training decisions. All original evaluation and PPO settings outside
the three grid axes remain unchanged. Use the same seed blocks and
paired evaluation games on both arms. In each group evaluate uniform
and starting policies for each arm, then run the two full populations
back to back. The original goes first on even groups, the selected
alternative first on odd ones. In group zero **also** train all 512
policies of each arm in separate processes after the two populations.
Shuffle the 1,024 standalone commands using Python Random seed 15111607.

Use the same M4 throughout. Timeout is 360 s per process. Keep every
attempt. Stop on a training or numerical failure and preserve it. No
replacement, suppression of low scores or adjustment after selection.
Require matching initial and non-clock checkpoint records for all
standalone controls and identical uniform game digests across arms.
The absolute task target is 70% mean wins in each arm with mean return
above uniform. Test this at 100K and 1M along with [the prior two
non-inferiority margins](../PLAN.md#quality-gates). Each lower bound of
a two-sided 95% interval must reach 0.98 for mean return ratio and
−2 percentage points for success difference. Test selected vs original
over all 5,120 seed pairs. Also compare batch vs standalone within each
arm for the first 512 pairs. Report misses separately.

The main reliability endpoint is the proportion of policies winning
fewer than 70 of their final 100 games. Estimate the paired difference
(selected minus original). To count as a reliability improvement
require its **upper** two-sided 95% bound below zero and all six
quality comparisons passing. Report zero wins and worst-decile outcomes
too. Use 20,000 percentile bootstrap draws of paired whole learners,
PCG64 seed 15,200,001 plus budget index (0 for 100K, 1 for 1M), and
15,200,003 for the two failure fractions. No pooling of development
and confirmation and no claim about other seed distributions.

Report paired median training-time reduction with 20,000 resamples of
ten complete process pairs, PCG64 seed 15,200,004. Report every
process timing, successful-policy count, mean score, setup and
end-to-end time independently of the quality outcome. Evaluate a
greater than 2% median time increase as a possible cost. Selection
and confirmation are supplemental, never replacements for the first
[quality study](../QUALITY.md).
