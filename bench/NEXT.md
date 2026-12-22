# What we plan to test next

Nothing on this page has been run. Each plan gets its own folder, and its exact
commands and seeds are committed before the first run. The
[benchmark rules](../BENCHMARK_RULES.md) apply. Plan B comes first.

## Plan B: one recipe, five games

Our best result is one game with settings tuned for it. This asks whether the
trainer works on games it wasn't tuned for.

**Question.** With one set of settings for every game, does MetalPuffer learn
Pong, Space Invaders, Drone, Enduro and Asteroids?

| Item | Choice |
|---|---|
| Games | PufferLib 5.0's own C code at `64e4570`, compiled unchanged into plugins |
| Recipe 1 | PufferLib's `default.ini`, which we did not choose |
| Recipe 2 | Our Breakout recipe with every input gain set to 1 |
| Budget | 10 million steps per game, the default in `default.ini` |
| Target | 90% of the median score of stock PufferLib 5.0, trained for the same steps with the same `default.ini`. Measured and committed before our runs |
| Scorer | The upstream C game and our CPU inference code, 1,024 games per policy, for both sides |
| Seeds | 10 fresh seeds per game and recipe. 30 before any headline |
| Also shown | Scores of untrained and random policies, and stock PufferLib with its own settings for each game |

**Rules for the settings.** No changes per game. That covers learning rates,
input gains, network size, reward scaling and observations. Settings are fixed
in one file, and its checksum goes in the plan.

**Winner rule.** A recipe learns a game if at least 9 of 10 seeds reach the
target. A recipe is general if it learns at least 4 of the 5.

**What would prove us wrong.** The better recipe learns fewer than 4 games. We
publish that and don't claim that MetalPuffer is general purpose.

**First checks.** Each plugin must match the upstream game exactly over one
million random steps before any training. The games run on the CPU here and in
PufferLib, so this plan tests learning, not GPU game speed.

### Why Snake and PointMass got worse

In the Breakout study we tried different learning rates for groups of inputs on
three more games, with 24 pairs of seeds each. Squared didn't change. Snake fell
from 25.9 to 24.7 and PointMass from 59.6 to 52.3. Each game had one set of
values, guessed from its input layout. Ending training sooner also hurt both.

Neither change touches the engine, so these losses don't show that the faster
kernels learn worse. They do show that this tuning is specific to Breakout.

**Question.** Did the guesses pick the wrong inputs, or change the overall
learning rate?

| Arm | Snake and PointMass |
|---|---|
| 1 | All gains 1 |
| 2 | The gains that did worse |
| 3 | The inverse of those gains |
| 4 | One gain for every input, with the same average size as arm 2 |

Use 24 fresh seeds per arm, paired by seed. If arm 4 loses as much as arm 2, the
overall learning rate explains it. If arm 3 beats arm 1, the guesses pointed the
wrong way. If neither happens, per-input tuning is not worth keeping outside
Breakout.

**Engine check.** Train both games and PufferLib's Squared with the fast kernels
on and off, using the same seeds and settings. A paired drop of more than 2% with
a 95% interval that excludes zero would mean the fast path costs learning
quality.

## Plan A: the same recipe on MetalPuffer and PufferLib

**Question.** With the same Breakout, settings, scorer and clock, how long does
each system take to train a policy that averages 700 points?

| Item | Choice |
|---|---|
| Systems | MetalPuffer on a base M4, and PufferLib 5.0 at `64e4570` on an NVIDIA GPU, named in every table |
| Shared recipe | PufferLib's `breakout.ini`, on both |
| Own best recipe | Each side gets the same number of tuning trials, on seeds that are never reused |
| Target | A mean of at least 700 of 864 over 1,024 games. 800 is also reported |
| Scorer | The same CPU program and game seeds for both sides |
| Clock | Process launch to exit, with compiling excluded and stated. Time through scoring is also shown |
| Seeds | 30 fresh seeds per system and recipe |

**Before timing.** Both versions of the game must match step for step, and both
trainers must compute the same loss and gradients from one saved batch. The
[earlier audit](head_to_head/RESULTS.md) lists what differed last time.

**Winner rule.** A system must reach 700 on at least 27 of 30 seeds. The faster
one wins if the 95% bootstrap interval for the ratio of median times excludes 1.
Otherwise it is a tie. The shared recipe and the own-best recipe are judged
separately.

**What would prove us wrong.** Our Breakout time depends on the recipe and not the
engine if, with the shared recipe, MetalPuffer needs more than 10% more steps than
PufferLib to reach the same score.

**What we expect.** The NVIDIA GPU will probably be faster, because the last
comparison was not close. The result is published either way, with the time split
into startup, rollout, training and scoring, so we know what to work on.
