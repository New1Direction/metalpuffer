# B learning-quality check: plan fixed before the runs (2026-12-15)

Question: does the final build (1132756) train B's agents as strong as the baseline (cb1ab54) at the same step count?
Pilot (12 seeds, 42 and 1-11, already run): training Elo lower in 10 of 12 seeds, paired sign-flip p = 0.025.

## Training
- B's exact command (300M steps, 8192 envs, bptt 16, 1 epoch, 2 minibatches) plus `--seed S --save CKPT`.
- 48 fresh seeds: 1000-1047 (none used before).
- Conditions, one run per seed each:
  - A0 = baseline cb1ab54
  - F  = final 1132756 (CPU share + deferred part, the default)
  - FL = final with MP_CPU_LAG=0 (CPU share, nothing deferred)
  - FS = final with MP_CPU_SHARE=0 (no CPU share; trains bit-identically to 9478414, checked on B for 16 iterations)
- Order: one block per seed; the 4 conditions in a random order inside each block (Python random.Random(20261215)).
  Through bench/bench.sh (GPU-quiet check, lock, retry when other GPU use is above 20%).

## Evaluation
- Referee: the baseline binary, with a measurement copy of the arena that also records seat 0's wins and losses
  (dynamics unchanged; checked to reproduce win_rate and ko_rate exactly).
- `--eval X --eval-opp Y --num-envs 4096 --episodes 81920 --seed E` (2048 arenas, 40 games each). X sits in seat 0.
- Every matchup is played in both seat orders with the same eval seed E, so both orders see the same starts.
- Score of X = (wins + 0.5 draws) / games, pooled over the two orders (equal games each).
- Stochastic policies (sampled actions, as in training) are the primary mode; deterministic (argmax, the tool's
  default) is secondary.

## Primary endpoint (one test)
Per seed s: S_s = F_s's score against A0_s (stochastic). H0: mean S = 0.5.
- Two-sided sign-flip permutation test on S_s - 0.5 (Monte Carlo, 1,000,000 flips), seeds as the units.
- 95% CI of the mean score: BCa bootstrap over seeds (100,000 resamples) and t interval.
- Also: t-test, Wilcoxon signed-rank, sign test; Elo equivalent 400*log10(S/(1-S)).
- Evidence of a regression: p < 0.05 and the CI below 0.5.

## Secondary (descriptive, or Holm-corrected within their family)
- Deterministic mode, same analysis.
- Wins, draws, losses per build.
- Training Elo (the trainer's final Elo against its own snapshot pool): paired by seed, same tests; distributions.
- Round robin, stochastic: all 96 A0 and F agents against each other in both seat orders (9120 evals, 81,920 games
  each, as for the matched pairs; changed before any eval ran). Bradley-Terry ratings (draws as half wins) on one Elo scale; per-build Elo distributions; per-seed paired
  rating difference; F's mean score against all A0 agents, with a permutation test that swaps labels within seeds.
- Seat bias: seat 0's mean score over all evals.

## Isolation (Holm correction over the 5 contrasts)
Matched pairs, both seat orders, stochastic (and deterministic as a check): FS vs A0, FL vs A0, F vs FS, F vs FL,
FL vs FS. Reading:
- FS vs A0 tests the Phase 1-4 changes (GPU only; 6ecd93a self-play pipeline, d839b00 and 5d9fb43 arithmetic).
- FL vs FS tests the CPU share without the deferred part; F vs FL tests the deferred part.
If FS vs A0 shows the regression, a second stage trains 6ecd93a (pipeline only) to split the Phase 1-4 changes.

No change to the trainer in this investigation.

## Follow-up (added after stage 1's results, before this stage ran)
Stage 1 points at the deferred part (F below FL and FS; FL and FS level with A0). The deferred part changes two
things: about 31% of each iteration's learner samples are trained one iteration late (stale), and the CPU computes
a larger part of the update (62% of the first minibatch, against about 10% in step). One more condition separates
them:
- FC = final with MP_CPU_SHARE=0.62 MP_CPU_LAG=0: the CPU trains 62% of every minibatch in step, nothing is stale
  (slower, since the GPU waits; for learning only). Seeds 1000-1047, B's command, --save.
- Tests: training Elo paired by seed at iterations 160-768 (21M-101M steps, where stage 1's F - FL gap is
  consistent) and at the end; head to head as in stage 1 (stochastic primary, both seat orders): F vs FC and FC vs
  FS, Holm over the two; FC vs A0 and FC vs FL descriptive.
- Reading: staleness is the cause if FC matches FS and FL while F stays below FC; the CPU's arithmetic is if FC
  falls short like F.
