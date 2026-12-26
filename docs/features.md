# Features

This page says what MetalPuffer can do. Speeds and scores are kept in
[throughput](../bench/THROUGHPUT.md) and [demo games](../bench/DEMOS.md), with
the conditions they were measured under.

## Training

- **PPO on the GPU.** The rollout, advantage estimates and updates run in Metal.
  The CPU encodes the next commands while the GPU works.
- **FlashPPO.** For small MLPs, one kernel gathers samples and runs the forward
  pass, the loss and backpropagation without leaving threadgroup memory. The CPU
  can take part of each minibatch, using Accelerate and NEON.
- **Independent learners.** Up to 2,048 separate policies can train in one
  process. See the [MiniGrid guide](../bench/learners/README.md).
- **TD3.** `--algo td3` trains continuous control from a replay buffer in GPU
  memory, with two critics, averaged target networks and delayed policy updates.
- **Curiosity.** `--rnd-coef` adds a reward for unfamiliar observations using
  random network distillation.
- **Imitation.** Record games with `--record-demos`, copy them with `--bc`, then
  improve the copy with PPO while `--kl-ref` and `--kl-coef` keep it close.
- **Self-play.** `--self-play` trains against saved earlier versions, favoring
  the ones it finds hardest, and rates them with Elo. `--eval-opp` plays two
  checkpoints against each other.
- **Several policies.** `--num-policies K` trains 2 to 4 separate policies in the
  same game.
- **Automatic difficulty.** `--curriculum` raises a game's difficulty when a
  metric you choose passes `--curr-target`.
- **Adaptive learning rate.** `--target-kl` lowers the learning rate when the
  policy changes too fast and raises it when changes are small.
- **Hyperparameter sweeps.** `--sweep` searches settings and keeps the best
  trade-offs between time and return.
- **Several Macs.** `--dist-mode sync` averages weights between machines and
  `--dist-mode pbt` lets each train at its own pace. This is **tested on one Mac
  over loopback**. We have not yet run it across separate machines.

## Networks

- **MLP or MinGRU.** Choose with `--arch`. MinGRU is recurrent, with highway
  connections.
- **Entity attention.** `--entity-obs E,K,D` handles up to 32 objects in any
  order, with empty slots masked out. `--entity-self-attn` also lets the objects
  attend to each other first.
- **Convolution.** `--obs-shape C,H,W` adds a 3×3 convolutional encoder.
- **Extra inputs for the critic.** A game can give the critic information the
  policy never sees. Exports leave the critic out.
- **Bounded continuous actions.** `--squash-actions` applies `tanh` and corrects
  the probabilities in training, imitation and both runtimes.
- **Half precision.** `--fp16` is the default. Master weights, optimizer state,
  advantages and losses stay in 32-bit.

## Your own games

- **Metal.** `--env-metal file.metal` compiles a game that runs entirely on the
  GPU. It can declare entity inputs, critic inputs, action masks, a render
  function and its own metrics.
- **C.** `--env-lib file.dylib` loads a compiled game that shares memory with the
  trainer. It supports teams, action masks, critic inputs, difficulty, rendering,
  image-shaped inputs and up to four metrics.
- **Templates.** `--init-env name` writes a working starting point in Metal, or
  in C with `--c11`.
- **Physics.** [physics2d.h](../shaders/physics2d.h) has circles, boxes, friction,
  springs, currents and distance sensors.
  [xpbd.h](../shaders/xpbd.h) has jointed bodies with motors. Both compile as Metal
  and as C11.
- **Other simulators.** [shm_bridge.c](../examples/shm_bridge.c) and
  [mp_shm_client.py](../runtime/mp_shm_client.py) connect a simulator in another
  process through shared memory.

## Watching, saving and using policies

- **Live view.** `--web port` streams the game and training curves to a browser.
- **Replays.** `--record-eval file.html` saves the best and worst games in one
  page, with the critic's estimate, actions, returns and recurrent state.
- **Logs and checkpoints.** `--log` writes one JSON line per iteration.
  `--save-best` keeps the best checkpoint so far.
- **Export.** `--export-infer` and `--convert` write `.json` or `.mpw` files. Run
  them in [JavaScript](../runtime/puffernet.js) or in
  [C11](../runtime/puffernet.h) with NEON or AVX2, without other dependencies.

## Requirements

Building needs Apple Clang with C++20 and the Metal, MetalPerformanceShaders,
Foundation, Accelerate, Cocoa and QuartzCore frameworks, which come with macOS
and the Xcode Command Line Tools. Some benchmark and analysis tools need Python
3.10 or later. `make reproduce` works with the Python 3.9 that comes with the
Command Line Tools.
