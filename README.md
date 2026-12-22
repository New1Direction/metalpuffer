<p align="center">
  <img src="assets/logo.png" width="160" alt="MetalPuffer logo" />
</p>

<h1 align="center">MetalPuffer</h1>

MetalPuffer trains reinforcement learning policies on the GPU in an Apple
silicon Mac. It is written in C11, Objective-C++ and Metal, and it needs only
macOS and the Xcode Command Line Tools. You can train a policy, score it and
add your own game in C11 or Metal.

It is inspired by Joseph Suarez's [PufferLib](https://github.com/PufferAI/PufferLib),
and its C plugin format is modelled on PufferLib's Ocean games. It is a separate
project, not a fork or a replacement.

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

**30 of 30 policies averaged at least 700 points.** The mean was 853 and the
lowest was 731.

- The recipe was tuned for Breakout, including separate learning rates for
  groups of inputs. The same kind of input tuning made two of three other games
  worse.
- The times leave out compiling. The first two rows use a build that had already
  run once.

Rerun all 30 seeds on your Mac with one command:

```bash
git clone --depth 1 https://github.com/New1Direction/metalpuffer.git && make -C metalpuffer reproduce
```

[How it was measured](bench/learning/README.md) ·
[Every launch](bench/learning/heldout.csv) ·
[What the command checks](bench/reproduce/README.md)

## Thousands of policies at once

MetalPuffer can also train many separate policies in one process. Each has its
own weights, optimizer and random seed. On MiniGrid FourRooms, the same Mac
trained 2,048 policies for one million decisions each in 66 seconds, about 32
million decisions per second. They won 99.9% of their final games, against 3.4%
before training.

- These policies see the whole board and are told where the goal is. MiniGrid
  normally shows only a 7×7 window, so this is an easier version of the task.
- The recipe was tuned for FourRooms. The speed is the median of three launches
  and leaves out setup and scoring.

[Results for all six tasks](bench/learners/experiments/CAPACITY.md) ·
[MiniGrid guide](bench/learners/README.md)

## Try it

```bash
git clone --depth 1 https://github.com/New1Direction/metalpuffer.git && make -C metalpuffer demo
```

This builds the trainer and opens a window where you can watch 512 policies
learn MiniGrid Empty 8×8. It is the easiest task here: there is one starting
board, and a lookup table of positions skips repeated work.

![The demo window after training, with 512 policies, a replay of one game and the learning curve](assets/minigrid-demo.png)

## Build

```bash
xcode-select --install   # once, if you don't have the command line tools
git clone https://github.com/New1Direction/metalpuffer.git
cd metalpuffer
make
./metalpuffer --env squared --arch mlp --layers 1 --hidden 64 \
  --num-envs 16384 --bptt 16 --epochs 1 --minibatches 1 \
  --total-steps 40000000 --no-tui
```

## Learn more

- [Features](docs/features.md), [training guides](docs/guides.md) and [command-line options](docs/cli.md)
- [How the engine works](docs/architecture.md) and [how to check it](bench/ENGINE_CHECKS.md)
- [Benchmark rules](BENCHMARK_RULES.md), [what we plan to test next](bench/NEXT.md) and [release notes](RELEASE.md)
- Results that don't meet our rules for this page: [throughput](bench/THROUGHPUT.md) and [demo games](bench/DEMOS.md)

[License](LICENSE)
