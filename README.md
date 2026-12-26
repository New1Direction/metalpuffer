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

## 1,000 people who don't exist

![A crowd of synthetic people in plain sweaters, and one of them up close](examples/metalhuman/people/people.jpg)

```bash
git clone --depth 1 https://github.com/New1Direction/metalpuffer.git && make -C metalpuffer people
```

Google's [GNM Head](https://github.com/google/GNM) model running live on Metal.
Every face is a random sample from it. Move the cursor and they look at it,
click a face to bring that person forward, press **Space** and they smile.

The first run downloads 57 MB from Google. It needs an Apple silicon Mac whose
GPU supports ray tracing in Metal, and has been tested on one, an M3 MacBook Air.
[How it works, its limits and credits](examples/metalhuman/people/README.md)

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
  worse](bench/transfer/README.md).
- Every game starts from the same position. Only the side each new ball goes
  varies, and training sees the same pattern of sides in every run.
- The times leave out compiling. The first two rows use a build that had already
  run once.

Train and score 30 more seeds on your Mac with one command:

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

- This is easier than standard MiniGrid. Each policy gets the 5×5 area around it,
  its own position, and the direction and distance to the goal. MiniGrid
  normally shows a 7×7 window and nothing beyond it.
- The recipe was tuned for FourRooms, and the trainer scored these games itself.
- Both figures are medians of three launches. The 66 seconds cover everything
  from launch to exit. The speed leaves out setup and scoring. The untrained
  score comes from a separate run of 512 policies.

Rerun it with `make -C metalpuffer reproduce-fourrooms`, which takes about 12
minutes.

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
- [MetalHuman](examples/metalhuman/README.md), a simulated body that learns to walk
- [How the engine works](docs/architecture.md) and [how to check it](bench/ENGINE_CHECKS.md)
- [Benchmark rules](BENCHMARK_RULES.md), [what we plan to test next](bench/NEXT.md) and [release notes](RELEASE.md)
- PufferLib on an NVIDIA RTX 5090 trained faster and scored higher in [our last comparison](bench/cross-platform/RESULTS.md)
- Results that don't meet our rules for this page: [throughput](bench/THROUGHPUT.md), [demo games](bench/DEMOS.md) and [CPU-only Breakout](bench/breakout_final/README.md)

[License](LICENSE)
