# Benchmark rules

These rules apply to every number in the README, release notes, posts and charts.
If a number fails a rule, it stays in `bench/` and out of public copy.

## The five gates

A headline number must pass all five.

1. **Someone else's test.** The task, score and target come from outside this
   repo, such as a PufferLib Ocean game at a pinned commit. Our own games are
   demos. Never call one by the same name as a known benchmark.
2. **It learned.** Report time to a fixed score. Never publish steps per second
   without the score reached in the same runs. Score the final policy with a
   separate evaluator, not the training log.
3. **It repeats.** At least 10 fresh seeds for a README number and 30 for a
   headline. Seeds used for tuning do not count. Show the median, the worst run
   and how many passed. Failed runs stay in the count.
4. **Fair opponent.** Both sides use the same game, scorer, clock and seed count.
   Tune both sides with the same budget, or label the other side "stock".
   GPU against CPU is never a headline.
5. **One command.** A stranger can reproduce it from a clean clone. The command,
   commit, machine and raw results are linked beside the number.

## Say it next to the number

Put these in the same table or sentence, never only in a linked file.

- Any shortcut that skips work, such as caching or lookup tables.
- Settings tuned for that one game.
- Starting weights that favor good actions. Also give the untrained score.
- How many different levels the evaluation used, if there are few.
- What the clock leaves out, such as startup, compiling or evaluation.
- Steps by frozen opponents. Give the learner's own rate too.
- Anything simulated, such as a multi-machine test run on one machine.

## Before running

Write these down and commit them first.

- The question, in one sentence.
- The metric and the target score.
- The seeds, the number of runs and the rule for calling a winner.
- The result that would prove us wrong.

Do not change them after seeing results. If something must change, record it as
an amendment and use fresh seeds.

## Before publishing

- [ ] Passes all five gates.
- [ ] A fresh rerun on the release commit agrees. If it is slower, publish the
      slower number.
- [ ] The strongest objection is written down and answered beside the result.
- [ ] A reviewer who did not run the benchmark has tried to break the claim.
- [ ] The README has at most three headline numbers.
- [ ] Older numbers replaced by this one are removed from the README.

## Instructions for coding agents

- Do not add or change a public number unless every gate passes. Say which gate
  failed and leave the result in `bench/`.
- Do not pick the best run, drop a failed seed or stop early on a good result.
- Do not describe a result as "fastest", "record" or "beats" without a link to
  the matched comparison.
- Report losses and inconclusive results as plainly as wins.
