<p align="center">
  <img src="assets/logo.png" width="160" alt="MetalPuffer logo" />
</p>

<h1 align="center">MetalPuffer</h1>

MetalPuffer trains reinforcement learning policies on the GPU in an Apple
silicon Mac. It is written in C11, Objective-C++ and Metal, and it needs only
macOS and the Xcode Command Line Tools. You can train a policy, score it and
add your own game in C11 or Metal.

It is inspired by Joseph Suarez's [PufferLib](https://github.com/PufferAI/PufferLib),
and its C plugin format is modelled on PufferLib's Ocean games. The two projects have separate codebases.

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

## Train and score Breakout

Use [PufferLib’s Breakout](https://github.com/PufferAI/PufferLib/tree/64e45702080a4fd60873ba0fbd0de6f08a16520b)
to check whether a policy learned the game. From a checkout, choose one of
these commands. Each builds a trainer, trains one initial policy and then
trains 30 more from scratch. A separate CPU program scores each policy over
1,024 games.

| Command | What the policy sees |
| --- | --- |
| `make reproduce` | The GPU trainer uses the full observation, including the bricks. |
| `make reproduce-cpu` | The CPU trainer reads eight inputs, including paddle and ball positions. It cannot see the bricks. |

Both recipes were tuned for this game. Every game starts in the same
position. The direction of each new ball varies. The two trainers also use
different scorers, so their times alone cannot tell you which device is faster.

[Check the recipes](bench/reproduce/README.md) ·
[CPU trainer and scorer](bench/cpu_breakout/README.md) ·
[Earlier results and limits](bench/reproduce/BASELINES.md)

## Train independent policies

`make reproduce-fourrooms` runs the [FourRooms recipe](bench/learners/README.md)
with 2,048 MiniGrid policies in one process. Each has its own weights,
optimizer state and random seed. The policy sees a 5×5 patch, its position
and the direction and distance to the goal. That gives it information missing
from MiniGrid’s usual 7×7 view.

The [M4 study](bench/learners/M4_RESULTS.md) covers training several policies
together. Duel Arena missed its final return target. The [evidence guide](bench/learners/EVIDENCE.md)
lists which checks you can run from this checkout and which need fresh data.

## Try it

```bash
git clone --depth 1 https://github.com/New1Direction/metalpuffer.git && make -C metalpuffer demo
```

This builds the trainer and opens a window where you can watch 512 policies
learn MiniGrid Empty 8×8. The task uses one starting board and a lookup table of
positions to skip repeated work. For a terminal run, use `make demo DEMO_VIEW=terminal`.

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

For a short installation check, [train, save and reload a policy](RELEASE.md#save-and-reload-a-policy).
The example writes the checkpoint and a replay to a fresh temporary directory.

## Learn more

- [Features](docs/features.md), [training guides](docs/guides.md) and [command-line options](docs/cli.md)
- [MetalHuman](examples/metalhuman/README.md), a simulated body that learns to walk
- [How the engine works](docs/architecture.md) and [how to check it](bench/ENGINE_CHECKS.md)
- [Benchmark rules](BENCHMARK_RULES.md), [what we plan to test next](bench/NEXT.md) and [release notes](RELEASE.md)
- PufferLib on an NVIDIA RTX 5090 trained faster and scored higher in [our last comparison](bench/cross-platform/RESULTS.md)
- Other studies include [throughput](bench/THROUGHPUT.md), [demo games](bench/DEMOS.md) and [CPU-only Breakout](bench/breakout_final/README.md)

[License](LICENSE)
