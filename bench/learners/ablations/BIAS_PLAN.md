# Isolate the starting action logits on Obstructed Maze

The original [option study](RESULTS.md) dropped `--action-bias` to
measure the default initialization. The [interaction initializer](../../../src/learners/runtime.hpp)
itself sets the seven biases to 0, 0, −2, −2, −2, −2, −2. These
are the explicit values in the maze recipe. Omitting the flag therefore
fails to remove the bias when interaction weights are enabled. Preserve
the original study and identify the two repeated configurations.

1. Compare the complete non-clock records for masks 1 and 5, then 3 and 7.
   Expect identical starting digests and policy records in each pair.
2. Add a separate control for each missing case. Override the biases
   with `--action-bias 0,0,0,0,0,0,0` in masks 1 and 3. The initialized
   interaction weights remain in place and all parameters still train.
   Verify every paired initial digest now differs. Require identical
   uniform episode digests on all arms.
3. Use the same seeds as the first study. These are additional conditions
   on 512 existing pairs, with the same 100 standalone comparisons,
   one million decisions, seven checkpoints, 100 held-out games and
   separate three-seed pilot. Retain all commands and outcomes, including
   every individual failure. Run mask 1 followed by 3 with no other
   change to their command order. Require all standalone identities
   and accounting checks before interpretation.
4. For each new condition compare to its explicit −2 control on
   the same input width and seeds. Use the [original contrasts](PLAN.md)
   at 100K and 1M. Report the absolute success, return and paired
   interval results, regardless of outcome. The comparison is
   supplemental. It does not reselect a model, change an earlier result
   or increase the number of independent seeds.
