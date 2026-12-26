# Earlier training results

These measurements come from earlier builds. They describe the original
experiments. They do not predict how quickly the current code will run.
The [review plan](INTEGRATION.md) explains which checks still stand between
these measurements and a performance claim on the [front page](../../README.md).

## PufferLib's Breakout on a base M4

A Mac mini with the base M4 chip trains a Breakout policy from scratch in about
0.4 seconds. The game is [PufferLib 5.0's Breakout](https://github.com/PufferAI/PufferLib/tree/64e45702080a4fd60873ba0fbd0de6f08a16520b),
where a perfect score is 864. We trained 30 policies on 30 new seeds and scored
each one over 1,024 games with a separate CPU program.

| 30 seeds | Median | Worst |
|---|---:|---:|
| Launch to trained policy | 0.40 s | 0.44 s |
| Launch to trained and scored policy | 0.89 s | 0.96 s |
| First launch after a rebuild, through scoring (10 builds) | 1.31 s | 3.04 s |

All 30 of these policies averaged at least 700 points, our own target. We have
trained this recipe on other new seeds too, and some fell short. Counting every
seed not used for tuning, **219 of 223 reached it.** The mean was 847 and the
lowest was 622.

- The recipe is tuned for this game. Most of its learning settings are
  PufferLib's own for Breakout. We added separate learning rates for groups of
  inputs, and that kind of tuning [made two of three other games
  worse](../transfer/README.md).
- Every game starts from the same position. Only the side each new ball goes
  varies, and training sees the same pattern of sides in every run.
- The times leave out compiling. The first two rows use a build that had already
  run once.

[Measurement protocol](../learning/README.md) ·
[Training runs](../learning/heldout.csv) ·
[First launches](../learning/first_launch/observations.csv) ·
[Additional launches](../verification/evidence/launches.csv) ·
[Paired runs](../verification/evidence/pairs.csv)

## Thousands of policies at once

MetalPuffer can also train many separate policies in one process. Each has its
own weights, optimizer and random seed. On MiniGrid FourRooms, the same Mac
trained 2,048 policies for one million decisions each in 66 seconds, about 32
million decisions per second. They won 99.9% of their final games, against 3.4%
before training.

- This is easier than standard MiniGrid. Each policy gets the 5×5 area around it,
  its own position, and the direction and distance to the goal. MiniGrid
  normally shows a 7×7 window and nothing beyond it.
- The recipe was tuned for FourRooms, and the trainer scored these games itself.
- Both figures are medians of three launches. The 66 seconds cover everything
  from launch to exit. The speed leaves out setup and scoring. The untrained
  score comes from a separate run of 512 policies.

[Results for all six tasks](../learners/experiments/CAPACITY.md) ·
[MiniGrid guide](../learners/README.md)
