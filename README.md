<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="assets/banner-dark-still.webp">
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/banner-light-still.webp">
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.webp">
    <img src="assets/banner-light.webp" width="880" alt="A chrome pufferfish swims past the word MetalPuffer, and the flat steel letters inflate">
  </picture>
</p>

MetalPuffer trains reinforcement learning policies on the GPU in an Apple silicon Mac. Train a policy, score it, and add your own game in one file. It is written in C11, Objective-C++ and Metal, and it needs only macOS and the Xcode Command Line Tools.

**[Watch 512 policies learn in your browser](https://new1direction.github.io/metalpuffer/)** · [Features](docs/features.md) · [Guides](docs/guides.md) · [Options](docs/cli.md) · [Release notes](RELEASE.md)

## Try it

```bash
git clone --depth 1 https://github.com/New1Direction/metalpuffer.git
make -C metalpuffer demo
```

This builds the trainer and opens a window where 512 policies learn a small game. Click one to watch it play. If the compiler is missing, run `xcode-select --install` first.

![Most of the demo window after training, with 512 policies, a replay of one game and the learning curve](assets/demo-window.png)

The game is MiniGrid Empty 8×8. It has one starting board, and the trainer uses a lookup table of positions to skip repeated work. Over SSH, use `make demo DEMO_VIEW=terminal`.

## Train your own policy

From the `metalpuffer` folder, build the trainer and train on the built-in Squared game. Then score the policy and save a replay you can open in a browser.

```bash
make
./metalpuffer --env squared --arch mlp --layers 1 --hidden 64 \
  --num-envs 16384 --bptt 16 --epochs 1 --minibatches 1 \
  --total-steps 40000000 --save squared.ckpt
./metalpuffer --env squared --eval squared.ckpt --episodes 500 --record-eval squared.html
```

To use a policy in your own program, [export it](docs/guides.md#8-using-a-trained-policy) to [JavaScript](runtime/puffernet.js) or [C11](runtime/puffernet.h).

## Add your own game

```bash
./metalpuffer --init-env my_game
./metalpuffer --env-metal my_game.metal --web 8080
```

The first command writes `my_game.metal`, a small working game for you to change. The second trains on it while you watch at `localhost:8080`.

A game is one file. Write it in Metal and it runs on the GPU. Add `--c11` to start from C instead, and it shares memory with the trainer.

## More to run

| ![Five steel mannequins walking on a running track](assets/walkers.jpg) | ![A crowd of synthetic people in plain sweaters, and one of them up close](examples/metalhuman/people/people.jpg) |
| --- | --- |
| **`make demo-walk`** A simulated body [learns to walk](examples/metalhuman/README.md) while you watch. | **`make people`** [1,000 people who don't exist](examples/metalhuman/people/README.md) look at your cursor. It downloads 57 MB and needs a GPU with ray tracing. |

Run `make drive-ppo` to train a [driving policy](src/drive/README.md#train-a-maneuver-policy). Metal tests its maneuvers against different traffic responses and brings difficult scenes back into training.

These three train from scratch and score what they trained. Their settings are tuned for the one game.

- `make reproduce` trains [PufferLib's Breakout](bench/reproduce/README.md) on the GPU, 31 times over. A separate CPU program scores every policy.
- `make reproduce-cpu` does the same [on the CPU alone](bench/cpu_breakout/README.md), with a policy that can't see the bricks.
- `make reproduce-fourrooms` trains 2,048 [independent policies](bench/learners/README.md) on MiniGrid FourRooms in one process. They are told which way the goal is.

## How fast is it?

We don't put a speed here yet. A number has to pass [five checks](BENCHMARK_RULES.md) first, and none of ours has passed them all. In [our last comparison](bench/cross-platform/RESULTS.md), PufferLib on an NVIDIA RTX 5090 trained faster and scored higher.

Everything we have measured is in `bench/`, including what failed. Start with [throughput](bench/THROUGHPUT.md), [how we check the engine](bench/ENGINE_CHECKS.md) and [what we plan to test next](bench/NEXT.md).

## Thanks

MetalPuffer is inspired by Joseph Suarez's [PufferLib](https://github.com/PufferAI/PufferLib), and its C plugin format is modelled on PufferLib's Ocean games. The two projects have separate codebases. [MIT license](LICENSE).

Star the repository to puff up the fish. The one at the [bottom of the page](https://new1direction.github.io/metalpuffer/#start) grows with the star count.
