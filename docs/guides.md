# Training guides

Each guide is a set of commands to run from the repository root after `make`.
The games in guides 1 to 5, 7, 9 and 10 are our own demos. What they scored and
how fast they ran is in [demo games](../bench/DEMOS.md). Those numbers are not
benchmarks.

- [The demo window](#the-demo-window)
- [Objects that change order](#1-objects-that-change-order)
- [A quadrotor in wind](#2-a-quadrotor-in-wind)
- [A game written in C](#3-a-game-written-in-c)
- [Continuous control, recording and imitation](#4-continuous-control-recording-and-imitation)
- [Self-play and several policies](#5-self-play-and-several-policies)
- [The built-in games](#6-the-built-in-games)
- [Several Macs](#7-several-macs)
- [Using a trained policy](#8-using-a-trained-policy)
- [Other algorithms and simulators](#9-other-algorithms-and-simulators)
- [A walking robot](#10-a-walking-robot)

## The demo window

`make demo` trains 512 policies on MiniGrid Empty 8×8 and shows them live. Click a
policy or use the arrow keys. Press **Space** to replay its latest game, **L** to go
back to live, **B** or **W** for the best or worst policy and **Esc** to close the
window. It stays open after training.

Over SSH, or when the output is redirected, the demo prints its progress and exits.
Use `make demo DEMO_VIEW=terminal` to choose that. The summary should show
512,000,000 training samples. Keep the `shaders` folder next to the program, because
it compiles them when it starts.

## 1. Objects that change order

Use `--entity-obs E,K,D` when objects appear, disappear or change slots. Pack
each observation as `[ego | entity_0 | ... | entity_{K-1}]`. The last feature of
each entity is 1 when the slot is in use and 0 when it is empty. A `.metal`
plugin can declare the same thing with `@mp_env entity_obs=8,8,8`.

```bash
# Train the cargo rescue demo
./metalpuffer --env-metal examples/gpu_sandbox_coop.metal --arch mlp --layers 1 --hidden 128 \
  --entity-embed 32 --entity-heads 4 --num-envs 4096 --bptt 32 --epochs 1 --minibatches 4 \
  --obs-rms --symlog --target-kl 0.015 --curriculum clear_rate --curr-target 0.75 --curr-step 0.25 \
  --total-steps 20000000 --save-best sandbox_best.ckpt --log sandbox.jsonl --export-infer sandbox.mpw

# Score it at full difficulty, with 5 crates and 3 hazards shuffled across 8 slots, and save a replay
./metalpuffer --env-metal examples/gpu_sandbox_coop.metal --eval sandbox_best.ckpt \
  --difficulty 1.0 --episodes 500 --record-eval sandbox_replay.html

# Train the same network without entity attention, for comparison
./metalpuffer --env-metal examples/gpu_sandbox_coop.metal --entity-obs 0,0,0 --arch mlp --layers 1 \
  --num-envs 4096 --bptt 32 --obs-rms --symlog --target-kl 0.015 --total-steps 16000000
```

## 2. A quadrotor in wind

[gpu_quadrotor.metal](../examples/gpu_quadrotor.metal) simulates two rotors,
gravity of 9.81 m/s², pitch and wind gusts of up to 2.6 m/s². The wind grows as
the policy improves. `--target-kl 0.015` lowers the learning rate when the
policy changes too quickly and raises it again when training settles.

```bash
# Train with a growing wind
./metalpuffer --env-metal examples/gpu_quadrotor.metal --arch mlp --layers 1 --hidden 128 \
  --num-envs 4096 --bptt 32 --epochs 2 --minibatches 4 --obs-rms --symlog --squash-actions \
  --target-kl 0.015 --curriculum waypoints --curr-target 2.5 --curr-step 0.25 \
  --lr 3e-3 --ent-coef 0.005 --total-steps 24000000 \
  --save-best quad_best.ckpt --log quad.jsonl --export-infer quad.mpw

# Score it in the strongest wind and save a replay you can open in a browser
./metalpuffer --env-metal examples/gpu_quadrotor.metal --eval quad_best.ckpt \
  --difficulty 1.0 --episodes 500 --record-eval quad_replay.html

# Create a starting point for your own game
./metalpuffer --init-env my_sim
./metalpuffer --init-env my_sim --c11
```

The last two commands write `my_sim.metal`, which has a render function, and
`my_sim.c`, for the C plugin interface. Both leave existing files and symlinks
untouched. If the name is taken, choose another one. If a write fails, inspect
the partial file before running the command again.

## 3. A game written in C

Include `envs/plugin_abi.h` and export `mp_plugin_spec`, `mp_plugin_init` and
`mp_plugin_step`. `mp_plugin_render` is optional. In
[ocean_coop_gather.c](../examples/ocean_coop_gather.c) the policy sees 18 local
features while the critic, which is used only in training, sees 22.
`--curriculum rescue_rate` strengthens the currents until one agent can't tow
alone. The CPU and GPU take turns through a shared event inside one command
buffer.

```bash
make examples
# Train the C plugin
./metalpuffer --env-lib examples/ocean_coop_gather.dylib --arch mlp --layers 1 \
  --num-envs 2048 --bptt 32 --epochs 2 --minibatches 4 --obs-rms --symlog \
  --curriculum rescue_rate --curr-target 0.85 --curr-step 0.25 \
  --total-steps 6000000 --save coop_ctde.ckpt --export-infer coop_ctde.mpw

# Score it at full difficulty and save a replay
./metalpuffer --env-lib examples/ocean_coop_gather.dylib --eval coop_ctde.ckpt \
  --difficulty 1.0 --episodes 500 --record-eval coop_replay.html
```

## 4. Continuous control, recording and imitation

`--squash-actions` keeps continuous actions in range with `tanh`. You can record
games with `--record-demos`, train a new policy to copy them with `--bc`, then
improve it with PPO while `--kl-ref` and `--kl-coef` keep it close to the copy.

```bash
# 1. Train a policy
./metalpuffer --env-metal examples/gpu_pointmass.metal --arch mlp --layers 1 \
  --squash-actions --obs-rms --symlog --ent-coef 0.001 --num-envs 4096 --bptt 32 \
  --epochs 2 --minibatches 4 --total-steps 16000000 --save pm_tanh.ckpt --export-infer pm_tanh.mpw

# 2. Record its games and save a replay
./metalpuffer --env-metal examples/gpu_pointmass.metal --squash-actions --eval pm_tanh.ckpt \
  --episodes 256 --record-demos pm_demos.bin --record-eval pm_replay.html

# 3. Train a new policy to copy them
./metalpuffer --bc pm_demos.bin --arch mlp --layers 1 --bc-epochs 30 --bptt 32 \
  --lr 3e-3 --ent-coef 0.0 --obs-rms --symlog --save pm_bc.ckpt

# 4. Improve the copy with PPO
./metalpuffer --env-metal examples/gpu_pointmass.metal --arch mlp --layers 1 \
  --squash-actions --obs-rms --symlog --ent-coef 0.001 --load pm_bc.ckpt --kl-ref pm_bc.ckpt \
  --kl-coef 0.02 --num-envs 4096 --bptt 32 --epochs 1 --lr 1e-3 --total-steps 8000000 --save pm_kl.ckpt
```

## 5. Self-play and several policies

```bash
# One against one, playing earlier versions of itself
./metalpuffer --env-metal examples/gpu_duel_arena.metal --arch mlp --layers 1 --self-play \
  --num-envs 4096 --bptt 32 --epochs 1 --minibatches 4 --total-steps 16000000 \
  --save duel.ckpt --export-infer duel.mpw

# Two separate policies, a predator and its prey
./metalpuffer --env-metal examples/gpu_predator_prey.metal --arch mlp --layers 1 --num-policies 2 \
  --num-envs 4096 --bptt 32 --epochs 1 --minibatches 4 --total-steps 16000000 \
  --save tag.ckpt --export-infer tag.json

# Play them against each other. tag.ckpt is the predator and tag.ckpt.p1 the prey
./metalpuffer --env-metal examples/gpu_predator_prey.metal \
  --eval tag.ckpt --eval-opp tag.ckpt.p1 --episodes 500 --record-eval tag_replay.html
```

## 6. The built-in games

The trainer includes Squared, Snake and Mini Breakout (built-in). Mini Breakout
is our own small game with 37 inputs. It is not PufferLib's Breakout, which has
118 inputs and lives in
[puffer_breakout.metal](../examples/puffer_breakout.metal). Their scores and
times can't be compared.

```bash
# Squared with a small network
./metalpuffer --env squared --arch mlp --layers 1 --hidden 64 --backend gpu \
  --num-envs 8192 --bptt 16 --epochs 1 --minibatches 4 --total-steps 16000000

# Mini Breakout (built-in)
./metalpuffer --env breakout --arch mlp --layers 1 --backend gpu \
  --num-envs 4096 --bptt 32 --epochs 2 --minibatches 4 --total-steps 24000000

# Snake with a convolutional encoder
./metalpuffer --env snake --backend gpu --obs-shape 3,12,12 --arch mlp --layers 1 --symlog \
  --num-envs 4096 --bptt 32 --epochs 1 --minibatches 4 --total-steps 16000000 \
  --save snake_conv.ckpt --export-infer snake_conv.mpw
```

## 7. Several Macs

This has been **tested on one Mac over loopback**. We have not yet run it across
separate machines, so expect rough edges and slower exchanges than on one Mac.

It uses plain TCP, so any network address should work. A Thunderbolt cable
between two Macs creates a link-local network that you can find with
`ifconfig bridge0`.

```bash
# Mode 1: every machine trains, then they average their weights every 4 iterations
# Mac 0 coordinates and trains
./metalpuffer --env-metal examples/gpu_quadrotor.metal --arch mlp --layers 1 --hidden 128 \
  --num-envs 4096 --bptt 32 --obs-rms --symlog --squash-actions --target-kl 0.015 \
  --dist-master 169.254.1.1:29500 --dist-rank 0 --dist-world 2 --sync-every 4 --dist-momentum 0.5 \
  --total-steps 24000000 --save quad_cluster.ckpt

# Mac 1 trains. Start them in any order. It retries for 15 seconds
./metalpuffer --env-metal examples/gpu_quadrotor.metal --arch mlp --layers 1 --hidden 128 \
  --num-envs 4096 --bptt 32 --obs-rms --symlog --squash-actions --target-kl 0.015 \
  --dist-master 169.254.1.1:29500 --dist-rank 1 --dist-world 2 --sync-every 4 --dist-momentum 0.5 \
  --total-steps 24000000

# Mode 2: each machine trains at its own pace and copies the best settings. Add these flags
# Mac 0: --num-envs 8192 --dist-mode pbt --dist-master 169.254.1.1:29500 --dist-rank 0 --dist-world 2 --sync-every 4
# Mac 1: --num-envs 2048 --dist-mode pbt --dist-master 169.254.1.1:29500 --dist-rank 1 --dist-world 2 --sync-every 4
```

## 8. Using a trained policy

Export during training with `--export-infer model.json` or `model.mpw`, or
convert a saved checkpoint with `./metalpuffer --convert model.ckpt model.mpw`.
If the critic had extra inputs, only the policy is exported. Both runtimes
support MinGRU, MLP, convolutional and entity networks.

```js
// Browser or Node.js
import { PufferNet } from './runtime/puffernet.js';

const net = PufferNet.fromJSON(await fetch('./sandbox.json').then(r => r.json()));
// Or the binary file: const net = PufferNet.fromMPW(await fetch('./sandbox.mpw').then(r => r.arrayBuffer()));
const state = net.createState();
const { actions, value } = net.step(obsFloat32, state, {
  done: false,
  deterministic: true,
  mask: legalMaskUint8, // optional: 1=legal, 0=illegal
});
```

```c
// Any C11 program. Uses ARM NEON or AVX2 when available
#include "runtime/puffernet.h"

MPInferNet net;
MPInferState st;
MPInferOut out;
mp_infer_load_mpw("sandbox.mpw", &net);
mp_infer_state_init(&net, &st, 42ULL);

// One agent
mp_infer_step_masked(&net, &st, obs, legal_mask, /*done=*/0, /*deterministic=*/1, &out);

// Many agents at once
mp_infer_step_batch(&net, states, obs_batch, masks_batch, dones_batch, /*B=*/64, /*det=*/1, outs_batch);
```

Timings for both runtimes are in [engine checks](../bench/ENGINE_CHECKS.md#inference-runtimes).
Exports use format version 5 when a policy has entity self-attention.

## 9. Other algorithms and simulators

This guide covers self-play with FlashPPO, curiosity rewards (RND), off-policy
training (TD3), a two-agent raft demo and a bridge to simulators in other
programs. FlashPPO turns on by itself for a one-layer, 64-unit FP16 MLP.

```bash
# Duel Arena with same-iteration updates. Prefix with MP_CPU_LAG=1 to measure deferred updates.
./metalpuffer --env-metal examples/gpu_duel_arena.metal --self-play --arch mlp --layers 1 --hidden 64 \
  --num-envs 8192 --bptt 16 --epochs 1 --minibatches 2 --total-steps 300000000 --no-tui

# Squared with FlashPPO, then the same environment with RND curiosity
./metalpuffer --env squared --arch mlp --layers 1 --hidden 64 --num-envs 16384 --bptt 16 --epochs 1 --minibatches 1 --total-steps 400000000 --no-tui
./metalpuffer --env squared --arch mlp --layers 1 --hidden 64 --rnd-coef 0.002 --num-envs 8192 --bptt 16 --epochs 1 --minibatches 2 --total-steps 20000000 --no-tui

# TD3 on the point mass demo
./metalpuffer --algo td3 --env-metal examples/gpu_pointmass.metal --hidden 128 \
  --num-envs 1024 --bptt 4 --td3-updates 1 --batch-size 1024 --replay-size 524288 --tau 0.02 --lr 1e-3 --total-steps 4000000 --no-tui
# TD3 on the quadrotor demo
./metalpuffer --algo td3 --env-metal examples/gpu_quadrotor.metal --hidden 128 \
  --num-envs 1024 --bptt 4 --td3-updates 2 --batch-size 1024 --replay-size 524288 --tau 0.02 --lr 1e-3 --explore-noise 0.2 --total-steps 6000000 --no-tui

# Two agents share a raft
./metalpuffer --env-metal examples/gpu_coop_raft.metal --entity-self-attn --arch mlp --layers 1 --hidden 64 \
  --num-envs 4096 --bptt 16 --epochs 2 --minibatches 4 --lr 3e-3 --total-steps 10000000 --no-tui

# Train on a simulator in another process through shared memory. The client is plain Python 3
make examples
python3 runtime/mp_shm_client.py --name mp_shm --num-envs 64 &
MP_SHM_NAME=mp_shm ./metalpuffer --env-lib examples/shm_bridge.dylib --arch mlp --layers 1 --hidden 64 \
  --num-envs 64 --bptt 16 --epochs 2 --minibatches 2 --lr 3e-3 --total-steps 250000 --no-tui
```

## 10. A walking robot

[xpbd.h](../shaders/xpbd.h) simulates jointed 2D robots with hinges, joint
limits, motors and ground friction. The same file compiles as Metal and as C11.
[gpu_walker2d.metal](../examples/gpu_walker2d.metal) uses it for a two-legged
walker with 7 bodies and 6 motors, 10 physics steps per control step and 50
control steps per second. It is loosely based on MuJoCo's Walker2d. It is a
different simulation, so its returns can't be compared with Walker2d's.

```bash
# Train with PPO
./metalpuffer --env-metal examples/gpu_walker2d.metal --arch mlp --layers 1 --hidden 128 \
  --num-envs 4096 --bptt 32 --epochs 2 --minibatches 4 --obs-rms --symlog --squash-actions \
  --ent-coef 0.0 --lr 3e-4 --target-kl 0.01 --total-steps 60000000 --save-best walker.ckpt

# Score it over 500 games and save a replay
./metalpuffer --env-metal examples/gpu_walker2d.metal --eval walker.ckpt --episodes 500 --record-eval walker_replay.html

# Train with TD3, keep the best checkpoint and export it
./metalpuffer --algo td3 --env-metal examples/gpu_walker2d.metal --hidden 128 --num-envs 1024 --bptt 4 \
  --td3-updates 2 --replay-size 1048576 --tau 0.02 --lr 1e-3 --obs-rms --total-steps 8000000 \
  --save-best walker_td3.ckpt --export-infer walker_td3.mpw
```

A larger FlashPPO kernel for 128-unit networks is available with
`MP_FLASH128=1`. It is off by default because it was no faster.
See [engine checks](../bench/ENGINE_CHECKS.md#flashppo-with-128-units).
