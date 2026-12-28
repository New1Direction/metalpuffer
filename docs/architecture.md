# How the engine works

## Memory

All buffers come from two blocks that are sized once at startup, so training
allocates nothing. See [arena.hpp](../src/arena.hpp).

- **GPU only:** half-precision weights, gradients, optimizer state, activations,
  rollouts and game state. macOS can compress these without loss. Game state
  moves to shared memory when `--web` is on.
- **Shared with the CPU:** master weights, running input statistics, episode
  statistics, the minibatch order, PPO metrics and plugin inputs and outputs.
  Shared memory lets checkpoints and plugins avoid copies.

One kernel clips the gradients, runs AdamW and refreshes the half-precision
weights over the whole parameter block.

## Networks

See [network.mm](../src/network.mm) and
[puffernet.metal](../shaders/puffernet.metal).

- **Rollout.** For MLPs with 64 or 128 units, one kernel per step normalizes the
  input, runs the network and samples the action. Intermediate values stay in
  13 KB of threadgroup memory, so two threadgroups fit on each GPU core.
- **Training.** Half-precision forward and backward passes use our own 8×8 matrix
  kernels in one command encoder each, in place of `MPSMatrixMultiplication`.
  Weight and bias gradients are computed together and split over the samples.
  Tall, narrow matrices use 32×32 tiles and wider ones use 64×64.
- **Entity attention.** Each thread handles one channel and shares values within
  a SIMD group, so it needs no threadgroup barriers. The output joins the agent's
  own features, the attention result and a masked average. `--obs-rms` leaves
  entity columns alone, so reordering the slots doesn't change the result.
- **Precision.** Activations and hidden states are 16-bit. Master weights, action
  spread, running statistics, optimizer state, advantages, loss ratios and
  gradient sums are 32-bit.
- **Shapes.** MinGRU layers fuse the gates and highway into one `[3H, H]` matrix.
  MLP layers use `[H, H]`. Both can take entity or convolutional encoders and a
  separate critic. Convolution runs in threadgroup memory during rollouts and
  through MPS matrix products during training.

## Sharing work between the CPU and GPU

- **`--backend gpu`** overlaps rollouts, advantage estimates and training.
  FlashPPO can split a minibatch between the CPU and GPU. A shared event tells
  the CPU when its inputs are ready, and the trainer adds up the gradients once
  the CPU has written its part.
- CPU sharing works for FlashPPO networks. `--cpu-mingru` and `--m4-maxout` add it
  for MinGRU networks. Both need half precision, one policy and one machine. It is
  off for `--async`, KL reference policies and distributed runs. MinGRU sharing is
  also off for self-play.
- **`--backend cpu`** runs the game on the CPU and the policy on the GPU. The two
  halves of the games take turns inside one command buffer, with a shared event
  between them, so there is no round trip to the driver at every step.
- With `--minibatches 1`, updates read the rollout directly and skip the gather
  step.
- In self-play, two opponent networks alternate, so updating one doesn't block
  the rollout.

The independent MiniGrid trainer has its own design notes in
[bench/learners/ARCHITECTURE.md](../bench/learners/ARCHITECTURE.md).

## Repository layout

```text
metalpuffer/
├── Makefile                    # Builds the trainer, Metal shaders and example plugins
├── README.md                   # Overview, training checks, demo and build steps
├── BENCHMARK_RULES.md          # What a public number has to pass
├── docs/                       # Features, guides, options and this page
├── bench/                      # Benchmarks, tests, run logs and results
├── site/                       # The web page, with the walkers and the live training compiled from this repository
├── shaders/
│   ├── common.h                # Shared structs, ActionSpec/Conv/Entity/FlashPPO/RND/TD3 params, PCG32 RNG
│   ├── physics2d.h             # Dual Metal + C11 2D rigid-body & fluid physics (circles, AABBs, springs, currents, raycasts)
│   ├── xpbd.h                  # Dual Metal + C11 articulated XPBD (capsules, hinges, joint limits, torques, frictional ground)
│   ├── puffernet.metal         # SRAM rollout, Zero-MPS SGM fwd/bwd/Split-K, Entity Self-Attn + Cross-Attn, Conv2D, MinGRU
│   ├── ppo.metal               # FlashPPO SRAM mega-kernel, GAE, PPO/KL/BC, GPU RND curiosity, FastTD3 kernels, AdamW
│   └── envs.metal              # Built-in games: squared, snake, Mini Breakout + custom telemetry helper
├── envs/
│   ├── puffer_env.h            # PufferLib Ocean-compatible zero-copy C11 Env ABI (+ CTDE, masks, difficulty, metrics)
│   ├── plugin_abi.h            # Drop-in --env-lib (.dylib) ABI v3 (CTDE, difficulty, RGBA render, masks, telemetry)
│   ├── squared.h / snake.h / breakout.h
├── runtime/
│   ├── puffernet.js            # Zero-dependency Browser & Node.js ESM runtime (.json/.mpw v1–v5, Entity Cross+Self-Attn, Conv2D, MLP & MinGRU)
│   ├── puffernet.h             # Zero-dependency C11 runtime (ARM NEON / AVX2 / 4x4 Batched SGEMM, .mpw v1–v5, Entity Cross+Self-Attn)
│   └── mp_shm_client.py        # Pure Python 3 stdlib zero-copy POSIX shm external simulator client + `py_grid_chase` demo
├── examples/
│   ├── ocean_coop_gather.c     # ABI v3 2-agent Co-op: CTDE(22) + Auto-Curriculum + Masking + RGBA render + rescue_rate
│   ├── shm_bridge.c            # ABI v3 zero-copy POSIX shm + FIFO doorbell bridge (`examples/shm_bridge.dylib`)
│   ├── gpu_walker2d.metal      # Demo: two-legged walker (`#include "xpbd.h"`, 7 bodies, 6 motors, continuous_tanh(6))
│   ├── gpu_coop_raft.metal     # Demo: 2-agent rafting (`#include "physics2d.h"` + Entity Self-Attn)
│   ├── gpu_sandbox_coop.metal  # Demo: cargo rescue (entity_obs=8,8,8 + Curriculum + RGBA render)
│   ├── gpu_quadrotor.metal     # Demo: 2D quadrotor (continuous_tanh(2) + Wind + RGBA render)
│   ├── gpu_pointmass.metal     # Demo: 2D thruster + drift currents + RGBA render (.metal)
│   ├── gpu_duel_arena.metal    # Demo: 1v1 "Sumo Dash Arena" + Self-Play + Masking + RGBA render (.metal)
│   ├── puffer_breakout.metal   # PufferLib 5.0's Breakout, ported to Metal
│   ├── puffer_squared.metal    # PufferLib 5.0's Squared, ported to Metal
│   ├── puffer_admiral.metal    # PufferLib 5.0's Admiral, ported to Metal
│   └── gpu_predator_prey.metal # Demo: predator and prey (--num-policies 2) + pillar + RGBA render (.metal)
└── src/
    ├── main.mm                 # CLI parser, --init-env scaffolder, --algo ppo|td3, --bc / --eval / --convert / --dist-*
    ├── arena.hpp               # Static contiguous Shared & Private (GPU-compressed) bump allocators + Blit clear
    ├── metal_ctx.hpp           # MTLDevice, 134 pipelines, ActionSpec/ConvSpec/EntitySpec, `#include "physics2d.h"` plugin loader
    ├── rnd.hpp                 # Native GPU Random Network Distillation (RND) intrinsic curiosity module (Zero-MPS FP16)
    ├── td3.hpp / td3.mm        # Native Off-Policy GPU FastTD3 engine (Private replay, Twin-Q, Polyak EMA, --save/--save-best/--load/--log/--export-infer)
    ├── dist.hpp                # Training over TCP between processes (tested on one Mac over loopback)
    ├── network.mm              # Zero-MPS FP16 PufferNet (SRAM rollout, Entity Self-Attn, Split-K dW+db, v9 ckpt)
    ├── ppo.mm                  # GPU rollouts, FlashPPO, PPO updates, RND and distributed training
    ├── cpu_ppo.hpp / .mm       # CPU FlashPPO gradients with Accelerate and NEON
    ├── cpu_share.hpp / .mm     # CPU scheduling, GPU handoff and load balancing
    ├── flash_spec.hpp          # Specialized FlashPPO pipelines
    ├── kernel_profiler.hpp     # Optional GPU timings per kernel
    ├── replay_inspector.hpp    # Base64 RGBA encoder, built-in renderers, self-contained HTML5 Replay Inspector emitter
    ├── protein.mm              # Pareto-frontier hyperparameter sweeper (time vs return)
    ├── dashboard.mm            # Live ANSI TUI + POSIX-socket HTTP/SSE Canvas dashboard (live plugin RGBA, cluster SPS, diff, Elo)
    └── tests.mm                # 26-way fp64 gradcheck + FlashPPO + RND + FastTD3 + Entity+SA invariance + physics2d/env parity
```
