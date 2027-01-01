# One recipe, five games

Does MetalPuffer learn at least four of the five games in [Plan B](../NEXT.md)
with the same PufferLib default settings?

## Registration

[recipe.json](recipe.json) fixes the upstream commit, budgets, flags and seeds.
Its SHA-256 is `b45ea9ae6e66f9f2014ef334e2b80f62ea0b024d3670acb2773d6be268fe308e`.
Use the games in file order. For each game and arm, take the ten consecutive
seeds starting at `first + seed_offsets[arm]`. These blocks do not overlap.
Keep failures and all per-episode data. No substitutions, tuning or early success stops.

Run from the repository root. Transfer the complete stock directory to the Mac
after the CUDA stage. Commit the calibrated targets before starting either
MetalPuffer training arm.

```bash
make five-games
python3 bench/five_games/run.py stock --out runs/five-stock
python3 bench/five_games/run.py calibrate --stock runs/five-stock --out runs/five-calibration
git add -- bench/five_games/targets.json
git commit --only -m "Freeze five-game thresholds before Metal training" -- bench/five_games/targets.json
python3 bench/five_games/run.py train --calibration runs/five-calibration --out runs/five-metal
python3 bench/five_games/run.py report --calibration runs/five-calibration --results runs/five-metal
```

## Environments and scoring

Before training on either machine, compare each compiled CPU plugin against a
direct build of the pinned C game for at least one million agent decisions
using action seed 8701. Require identical observations, rewards and terminal
flags, including resets. Preserve upstream training semantics. In particular,
Enduro clears the terminal flag on a failed day during its soft reset.

Use one independent CPU evaluator on the Mac for both trainers. Discrete
actions take the largest logit, continuous actions take the mean. Start each
episode with fresh recurrent state. Each policy plays the same 1,024 games
with environment seeds 600000 through 601023. Report the mean upstream score
for Pong (point difference), Space Invaders and Asteroids. For Drone use
upstream's equally weighted mean of hover and race mean scores, evaluating one
drone per world. For Enduro count completed days, stopping at the first failed
day or ten completed days. Failure to finish within 250,000 decisions, a
nonfinite value, missing policy or incomplete run fails that seed. Random
play uses uniform discrete actions or four independent uniform values in
[-1, 1] for Drone, with its action stream seeded by episode seed. It is a
diagnostic only.

## Arms and budgets

Read the exact budgets from each pinned game INI. Each arm uses the largest
whole number of its own rollouts within the budget, matching PufferLib's
rounding. Count samples used in updates. MetalPuffer's asynchronous path also
collects a final unused rollout. These are learning checks, with no timing
or hardware ranking.

* Stock uses the default INI training, policy and vector settings, retaining
  each game's environment arguments. Tuned stock uses its game INI. Both use
  the upstream CPU game and NVIDIA learner. Both keep the special Asteroids
  encoder. Stock reads the raw budget and floors internally.
* Untrained policies are the main MetalPuffer initialization exported at zero
  updates. The main arm maps the default INI to MetalPuffer's plain MinGRU,
  uniform initialization, FP16, Muon, cosine decay, clamped training rewards,
  recomputed advantages and one epoch of 32 minibatches. This fixes equivalent
  settings across games. Learner implementations differ, including precision,
  encoder, gating, optimizer details and update order.
* The second arm uses the Breakout gpu-short hyperparameters with all input
  gains at unity. GPU game dispatch optimizations are omitted for CPU plugins.
  It cannot change the main verdict.

## Decision

A game's target is the untrained median plus 90% of the difference between
the stock and untrained medians. Freeze it only if all ten scores in each
calibration block are available and at least nine stock scores strictly exceed
the largest untrained score. Otherwise record no verdict and count the game
as not learned. Report the tuned arm separately.

A game passes when at least nine of ten main policies reach or exceed its
target. Report failures, the count, median and worst finished score in each
arm. Fewer than four passing games refutes the claim. Report that outcome
even if the Breakout settings do better. No public speed claim follows from
this study. Any change after a measured run requires a recorded amendment and
fresh seeds under the [benchmark rules](../../BENCHMARK_RULES.md).
