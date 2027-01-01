# What we plan to test next

The [five-game benchmark](five_games/README.md) starts with CPU checks.
The learning comparison still needs CUDA and Metal runs. Each plan gets its
own folder, with commands and seeds committed before the first run. The
[benchmark rules](../BENCHMARK_RULES.md) apply.

## Plan B: one recipe, five games

Our best result is one game with settings tuned for it. This asks whether the
trainer works on games it wasn't tuned for.

**Question.** With one set of settings for every game, does MetalPuffer learn
Pong, Space Invaders, Drone, Enduro and Asteroids?

| Item | Choice |
|---|---|
| Games | PufferLib 5.0's own C code at `64e4570`, compiled unchanged into plugins |
| Main recipe | PufferLib's `default.ini`, which we did not choose. It decides the result |
| Second recipe | Our Breakout recipe with every input gain set to 1. Reported, but it can't rescue a failed main recipe |
| Budget | PufferLib's own step count for each game: Pong 8 million, Space Invaders 50, Drone 89, Enduro 59 and Asteroids 100 |
| Scale | 0 is the median of 10 untrained policies. 1 is the median of 10 runs of stock PufferLib 5.0 with the same `default.ini` and steps |
| Target | 0.9 on that scale. Measured and committed before our runs |
| Scorer | The upstream C game and our CPU inference code, 1,024 games per policy, for both sides |
| Seeds | 10 fresh seeds per game and recipe. 30 before any headline |
| Also shown | Random play, and stock PufferLib with its own settings for each game |

The step count is the only thing that differs between games. The 10 million in
`default.ini` is too short for some of them. An Enduro day lasts about 15,600 steps,
and 10 million steps over 4,096 games is 2,441 each.

Enduro is scored by days completed, because its raw score rewards any driving. A game
stops after ten days, where PufferLib's own measure is full.
PufferLib trains Asteroids with a special network. We can't use it with one shared
recipe, so its lead there may come from the network.

**When a target counts.** Stock PufferLib must have learned the game. At least 9 of
its 10 runs must score above all 10 untrained policies. If they don't, the game has
no verdict and counts as not learned.

**Rules for the settings.** No changes per game. That covers learning rates,
input gains, network size, reward scaling and observations. Settings are fixed
in one file, and its checksum goes in the plan.

**Winner rule.** MetalPuffer learns a game if at least 9 of 10 seeds of the main
recipe reach the target. The result is general if it learns at least 4 of the 5.

**What would prove us wrong.** The main recipe learns fewer than 4 games. We
publish that and don't claim that MetalPuffer is general purpose.

**First checks.** Each plugin must match the upstream game exactly over one
million random steps before any training. The games run on the CPU here and in
PufferLib, so this plan tests learning, not GPU game speed.

### Why Snake and PointMass got worse

Two changes to the settings hurt these games. [All 624 runs](transfer/README.md)
compare them with 24 pairs of seeds each.

- **Separate learning rates for groups of inputs.** Snake fell from 25.9 to 24.7 and
  PointMass from 59.6 to 52.3. Each game had one set of rates, guessed from its
  input layout.
- **Finishing the learning-rate decay at the end of training.** Snake fell from 27.0
  to 25.1 and PointMass from 59.6 to 59.2. Four updates per round instead of two won
  back part of Snake's loss and more than all of PointMass's.

Neither change touches the engine, so these losses don't show that the faster
kernels learn worse. The second one is already explained. The first is not.

**Question.** Did the guesses favor the wrong inputs, or just make the first layer
learn too fast or too slowly overall? These rates only affect the first layer.

| Arm | Snake and PointMass |
|---|---|
| 1 | The same rate for every input |
| 2 | The guessed rates that did worse |
| 3 | The inverse of those rates |
| 4 | One rate for every input, chosen so the first layer's updates are as large on average as in arm 2 |

Use 24 fresh seeds per arm, paired by seed, and 95% intervals.

| Result | What it means |
|---|---|
| Arm 4 loses to arm 1, and arms 2 and 4 can't be told apart | The size of the first layer's updates explains the loss |
| Arm 3 beats arm 1 | The guesses pointed the wrong way |
| Arm 2 loses to arm 4 | Which inputs were favored matters |
| None of these | We drop per-input rates outside Breakout |

**Engine check.** Train both games and PufferLib's Squared with the fast kernels on
and off, using the same seeds and settings. The fast path passes only if the whole
95% interval for the paired change is above −2%. A wide interval fails, and needs
more seeds.

## Plan A: the same recipe on MetalPuffer and PufferLib

**Question.** With the same Breakout, settings, scorer and clock, how long does
each system take to train a policy that averages 700 points?

| Item | Choice |
|---|---|
| Systems | MetalPuffer on a base M4, and PufferLib 5.0 at `64e4570` on an NVIDIA GPU, named in every table |
| Shared recipe | PufferLib's `breakout.ini`, on both |
| Own best recipe | Both sides get the same number of tuning trials. Our earlier Breakout search counts toward ours, and its size goes in the plan. Seeds are never reused |
| Target | A mean of at least 700 of 864 over 1,024 games. 800 is also reported |
| Scorer | The same CPU program and game seeds for both sides |
| Clock | Process launch to exit, with compiling excluded and stated. Time through scoring is also shown |
| Steps to 700 | A separate, untimed run saves the policy every 128,000 steps and scores each one. The first to average 700 counts |
| Seeds | 30 fresh seeds per system and recipe |

**Before timing.** Both versions of the game must match step for step, and both
trainers must compute the same loss and gradients from one saved batch. The
[earlier audit](head_to_head/RESULTS.md) lists what differed last time.

**Winner rule.** A system must reach 700 on at least 27 of 30 seeds. The faster
one wins if the 95% bootstrap interval for the ratio of median times excludes 1.
Otherwise it is a tie. The shared recipe and the own-best recipe are judged
separately.

**What would prove us wrong.** Our trainer learns worse than PufferLib's if, with the
shared recipe, its median steps to 700 are more than 10% higher.

**What we expect.** The NVIDIA GPU will probably be faster, because the last
comparison was not close. The result is published either way, with the time split
into startup, rollout, training and scoring, so we know what to work on.
