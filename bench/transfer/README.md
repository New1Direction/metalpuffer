# Does the Breakout tuning help other games?

Mostly not. These are 624 training runs on five small games, with 24 seeds for
each setting. Every comparison pairs runs with the same seed. All policies trained
for 6,864,896 decisions, and the trainer then scored each over 1,024 games.

## Separate learning rates for groups of inputs

On Breakout we gave groups of inputs their own learning rates. Here each game got
one set of values, guessed from its input layout before any run, and never tuned.

| Game | Same rate for all | Guessed rates | Change | 95% interval |
|---|---:|---:|---:|---:|
| Squared (built-in) | 0.93 | 0.93 | 0.00 | 0.00 to 0.00 |
| Snake | 25.90 | 24.67 | -1.23 | -1.87 to -0.59 |
| PointMass | 59.63 | 52.32 | -7.31 | -9.42 to -5.24 |

Snake gave its 432 board inputs 0.25 and two small position inputs 8. PointMass gave
its two velocity inputs 4. Built-in Squared doubled six position inputs. Every other
input kept 1.

## Finishing the learning-rate decay at the end of training

The faster decay reaches zero when training ends. The slower one would have taken
762 rounds and was stopped at the same point, round 419. Both used two updates per
round.

| Game | Slower decay | Faster decay | Change | 95% interval |
|---|---:|---:|---:|---:|
| Squared (built-in) | 0.93 | 0.93 | 0.00 | 0.00 to 0.00 |
| Duel Arena | 3.01 | 3.01 | 0.00 | -0.01 to 0.00 |
| PufferLib's Squared | 0.39 | 0.11 | -0.27 | -0.31 to -0.24 |
| Snake | 26.98 | 25.13 | -1.85 | -2.36 to -1.37 |
| PointMass | 59.59 | 59.15 | -0.44 | -0.49 to -0.39 |

## Four updates per round instead of two

Both used the faster decay.

| Game | Two updates | Four updates | Change | 95% interval |
|---|---:|---:|---:|---:|
| Squared (built-in) | 0.93 | 0.93 | 0.00 | 0.00 to 0.00 |
| Duel Arena | 3.01 | 3.01 | 0.00 | -0.01 to +0.01 |
| PufferLib's Squared | 0.11 | 0.33 | +0.21 | +0.17 to +0.25 |
| Snake | 25.13 | 26.04 | +0.90 | +0.39 to +1.43 |
| PointMass | 59.15 | 59.87 | +0.72 | +0.67 to +0.76 |

## What this shows

These are changes to settings. Neither side of a pair used a different engine, so
the losses don't say that the faster kernels learn worse. They do show that the
Breakout settings are not a general recipe. [What we plan to test
next](../NEXT.md#why-snake-and-pointmass-got-worse).

`python3 bench/transfer/check.py` rebuilds these tables from [runs.csv](runs.csv).
The intervals are not adjusted for making several comparisons.
