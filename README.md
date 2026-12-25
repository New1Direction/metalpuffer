<p align="center">
  <img src="assets/logo.png" width="220" alt="metalpuffer logo" />
</p>

<h1 align="center">metalpuffer</h1>

<p align="center">
  <strong>Native reinforcement learning on Apple silicon</strong>
</p>

MetalPuffer is a standalone reinforcement learning engine for Apple Silicon, written in C11, Objective-C++ and Metal. It is inspired by Joseph Suarez's [PufferLib](https://github.com/PufferAI/PufferLib) (upstream) and is Ocean-compatible. It is not a fork and not a replacement for PufferLib.

Train a policy, evaluate a checkpoint or add your own simulation in C11 or Metal. The trainer uses only macOS system frameworks.

[Build](#build) · [Training examples](#training-examples) · [CLI reference](#cli-flag-reference) · [Benchmark results](bench/RESULTS.md) · [Self-play study](bench/logs/h2h-b48/README.md) · [MetalHuman](examples/metalhuman/README.md)

## Watch a human learn to walk

![Five metal mannequins on a running track fall over, wobble, then walk while a chart shows each attempt lasting longer](assets/metalhuman-demo.gif)

```bash
git clone --depth 1 https://github.com/New1Direction/metalpuffer.git && make -C metalpuffer demo-walk
```

A policy trains on your Mac's GPU while the window plays its newest version.
It takes about a minute on a base M3 MacBook Air, with no Python or PyTorch.
The clip shows four moments of one run at normal speed. Recording it slowed
that run to about 75 seconds. A walker turns turquoise after 20 seconds on
its feet.

The stepping rhythm is built in. Training learns the corrections that keep
the body upright. Press **Space** for new attempts and **Esc** to close the
window, which also stops the training.
[How MetalHuman works](examples/metalhuman/README.md)

## Try the MiniGrid demo

On an Apple silicon Mac with Xcode Command Line Tools, run this in the
checkout to build the trainer locally and watch 512 policies learn
to reach the goal in MiniGrid Empty 8×8.

```bash
make demo
```

Starting from scratch? This single command clones the default branch
into a new directory and runs the same demo.

```bash
git clone --depth 1 https://github.com/New1Direction/metalpuffer.git && make -C metalpuffer demo
```

Click a policy or use the arrow keys. Press **Space** to replay its
latest rollout, **L** to go live and **Esc** to close the window.
The dashboard stays open after training. In an SSH session or with
redirected output, the demo prints progress and exits automatically.
Use `make demo DEMO_VIEW=terminal` to choose that mode locally.

The final summary should show **512,000,000 training samples**.
The success column measures wins on separate evaluation games.
The trainer and its build files stay in the checkout. No Python,
server, package manager or administrator privileges are needed for
the demo. Keep the shader sources alongside the executable.

![Completed Empty 8×8 demo showing 512 trained policies, a replay and the learning curve](assets/minigrid-demo.png)

[Release notes and checks](RELEASE.md) · [MiniGrid guide](bench/learners/README.md)

### Independent MiniGrid training on a base M4

We trained 512 policies together on each of 16 tasks and repeated every
seed in its own process. The weights and evaluation results had matching
digests at all seven checkpoints for all 8,192 pairs.

| Check | Result |
|---|---:|
| Task-level quality checks at 100K and 1M decisions | 32/32 passed |
| Paired checkpoints with matching records | 57,344/57,344 |
| Individual policies meeting their final task target | 8,173/8,192 |

The optimized build reproduced the original results on the same seeds.
[Run MiniGrid](bench/learners/README.md) · [See results by task](bench/learners/QUALITY.md) · [Verify the replication](bench/learners/experiments/REPLICATION.md)

The [scaling study](bench/learners/experiments/CAPACITY.md) tested up to
**2,048 policies and 32,768 environments** on six tasks. On Empty 8×8,
median training throughput reached 176.16 million decisions per second
at 1,024 policies and 173.87 million at 2,048. These rates exclude setup
and evaluation. The report also gives end-to-end times for each task.

### Metal and CPU JAX on the same M4

In a [separate full-board comparison](bench/learners/controls/POPULATION.md),
both implementations met all six mean success targets at one million
decisions per policy. Four tasks passed the paired quality test in both
directions. Metal compared with JAX was inconclusive on DoorKey and
KeyCorridor. At 100,000 decisions only Empty 8 passed in both directions.

These timings compare Metal on the integrated GPU with CPU JAX running
NAVIX PPO and a shared game callback. Each configuration ran once.
[Check the scores and intervals](bench/learners/controls/README.md).

### Upstream Breakout on a base M4

The [GPU-only recipe](bench/learning/README.md)
averaged **853.39 raw points** across 30 fresh policies. Each scored at least
700 over 1,024 independent CPU games. On an already used build, launching
the trainer, saving the policy and scoring it took **0.894 s median, 0.961 s
worst**. Ten more consecutive runs finished in under a second.
[First launches after rebuilding](bench/learning/README.md#first-launch-after-rebuilding)
took **1.310 s median** excluding compilation. None of ten finished in
under a second. All ten second launches did. OS caches were uncontrolled.

The [earlier two-layer M4 study](bench/looped_m4/README.md) measured
2.7495 s to 700 using a different timing and stopping rule. The
[historical PufferLib 5.0 comparison](bench/cross-platform/RESULTS.md)
includes the RTX 5090. The [later parity audit](bench/head_to_head/RESULTS.md)
explains why the historical timings cannot establish a fresh cross-system ratio.

## Quick start

With the Xcode Command Line Tools installed, run these commands from the repository root.

```bash
make
./metalpuffer --env squared --arch mlp --layers 1 --hidden 64 \
  --num-envs 16384 --bptt 16 --epochs 1 --minibatches 1 \
  --total-steps 40000000 --no-tui
```

## FlashPPO on the base M4

FlashPPO splits each minibatch between the CPU and GPU. These measurements compare the defaults on an M4 Mac mini (10 GPU cores, 16 GB) with [the previous trainer](https://github.com/New1Direction/metalpuffer/commit/cb1ab54ebbcdaca7097742d92f1cc468cf8b2299).

| Task | Previous steps/s | Default steps/s | Learner samples/s | Speedup |
|---|---:|---:|---:|---:|
| Squared | 32.96M | **63.71M** | 63.71M | 1.93× |
| Duel Arena self-play | 38.02M | **66.80M** | 33.40M | 1.76× |
| Breakout | 27.34M | **49.06M** | 49.06M | 1.79× |

Squared and Breakout show medians of three interleaved runs. Duel Arena shows medians across 48 matched seeds. Its step count includes the frozen opponent, so the learner trains on half the steps. The final summary and JSONL logs report both rates.

For built-in Breakout, the [tuned FlashPPO command](bench/BREAKOUT_UNDER_1S.md#reproduction) cut median training time from 4.89 s to **0.881 s**. All ten cold runs finished above 20 return, with a worst time of 0.8945 s. The ten warm runs also passed, with a median of 0.905 s. The table above keeps the original 240M-step throughput comparison.

Self-play applies CPU gradients in the same iteration by default. Setting `MP_CPU_LAG=1` lets the CPU finish part of the first minibatch one iteration later. That mode reached **76.39M steps/s** (38.20M learner samples/s), but scored 46.93% against the previous trainer in paired games, compared with 49.67% for the default. Draws count as half a point. The study could not rule out a loss of playing strength.

Use `MP_CPU_LAG=0` to keep all updates in the same iteration for single-agent tasks. Use `MP_CPU_SHARE=0` for GPU-only training. Set `MP_CPU_THREADS` to change the number of CPU training threads. Automatic work sharing adapts to timing, so identical seeds can produce different weights. See the [commands, measurements and limitations](bench/RESULTS.md).

## Engine features

- **Metal training and inference**
  - **FlashPPO** keeps the network weights in threadgroup memory and fuses sample gathering, the forward pass, PPO loss and backpropagation. The CPU share uses Accelerate for matrix products and NEON for activations and loss calculations.
  - **SRAM-Pinned "Zero-DRAM Mega-Kernel" Rollout (`sgm_mlp_fused_rollout_h64/h128_f16`):** Fits entire inline `obs_rms` + Encoder + $L\times$MLP + Actor/Critic + PCG32 sampling (or bootstrap) inside **13 KB threadgroup SRAM** (2 full threadgroups/core on Apple M4) with **zero intermediate activation DRAM writes/reads** — cutting `squared` rollout time by **3.03×** (`2.82ms → 0.93ms`, **141M rollout SPS**, and **130.8M eval SPS**)!
  - **Zero-MPS All-Simdgroup Forward/Backward + Split-K Fused `dW+db` (`32×32` & `64×64`) + Fused `dX+SiLU_bwd` + Single-Pass Heads:** Eliminates `MPSMatrixMultiplication` Split-K starvation on tall-skinny RL matrices (`dW_ent`, `dW_kv`, `dW_actor`, `dW_critic`) and runs the ENTIRE FP16 forward pass and ENTIRE FP16 backward pass in **one `MTLComputeCommandEncoder` each** — accelerating Entity Cross-Attention training by **3.67×–4.09×** (`171.9ms → 46.88ms` @ `d=64`, **`3.59M SPS`** @ `d=32, H=64`, **`2.78M SPS`** @ `d=32, H=128`)!
  - **Entity Self-Attention Transformer (`--entity-self-attn`), Native GPU RND Curiosity (`--rnd-coef`), & Off-Policy GPU FastTD3 (`--algo td3`):**
    - **`--entity-self-attn`:** Adds a Flash online-softmax masked Multi-Head Entity-to-Entity Self-Attention block with residual (`E_1 = E_0 + MHSA(E_0)`) before ego cross-attention so objects/teammates/hazards reason relationally about each other before the policy attends to them (checkpoint v9, exact permutation invariance `0.000e+00`, zero mask leak).
    - **`--rnd-coef <float>` (`src/rnd.hpp`):** Native GPU Random Network Distillation (frozen target MLP + trained predictor MLP `obs → 64 → 32`, running Welford RMS bonus normalization) in a single Zero-MPS FP16 encoder — `99.4%` MSE drop / `467.9×` OOD novelty sensitivity while still running at **`18.85M SPS`** end-to-end!
    - **`--algo td3` (`src/td3.hpp`, `src/td3.mm`):** Full off-policy continuous control on GPU with a static `MTLResourceStorageModePrivate` circular replay buffer, Twin Q-Critics (`Q1, Q2`), Polyak EMA targets, target policy smoothing, delayed actor updates, and pre-tanh action regularization — hitting **`1.51M SPS`** (`54.71` return, peak `57.77` in `2.65s`) on `pointmass` and **`820K SPS`** (`30.91` return, peak `31.48`, `3.25` waypoints, `98.6%` survival in `7.32s`) on `quadrotor`!
  - **Dual Metal/C11 2D Rigid-Body Physics (`shaders/physics2d.h`) & Zero-Copy POSIX `shm` External Bridge (`examples/shm_bridge.c` + `runtime/mp_shm_client.py`):**
    - **`shaders/physics2d.h`:** Single-header 2D rigid-body & fluid physics library (circles, AABBs, Coulomb friction + restitution, damped spring/grab tow-ropes, hydrodynamic currents, 2D lidar raycasts) that compiles identically in Metal (`#include "physics2d.h"`) and C11 with **`0.000e+00` bit-for-bit parity** across 200-step multi-body rollouts! Showcased in [examples/gpu_coop_raft.metal](examples/gpu_coop_raft.metal) (2-agent cooperative river rafting rescue).
    - **`examples/shm_bridge.dylib` + `runtime/mp_shm_client.py`:** Zero-dependency POSIX `shm_open` shared-memory tensor plane + 1-byte FIFO doorbells connecting ANY external Python/Gymnasium/MuJoCo/Rust/Go/Godot simulator to `metalpuffer` with zero pip packages and zero serialization (**`188,953 SPS`** live end-to-end from pure stdlib Python 3!).
  - **Zero-Dependency Multi-Mac Distributed Metal Cluster (`src/dist.hpp`, `--dist-*`):** Pure POSIX `TCP_NODELAY` networking built for **Thunderbolt 4/5 Bridge (40–80 Gbps)**, 10GbE, or LAN with zero MPI/NCCL/third-party deps:
    - **`--dist-mode sync` (Local-SGD & DiLoCo-PPO):** Broadcasts initial weights from Rank 0, AllReduces flat FP32 `weights_arena` every `--sync-every K` iterations (with optional DiLoCo outer momentum `--dist-momentum`), and pools `obs_rms`/`c_rms` **exactly** across Macs via incremental parallel Chan's Welford formula (**bit-identical weights & RMS verified across 2-rank & 4-rank clusters**).
    - **`--dist-mode pbt` (Async Heterogeneous Population-Based Training):** Non-blocking `poll()` coordinator thread on Rank 0 lets mixed Apple Silicon Macs (e.g. M4 Max + M4 + M2) train at full independent speed with **zero barrier stalls**, automatically exploiting top-rank weights and mutating `(lr, ent_coef, clip_coef)`.
  - **Permutation-Invariant Entity Multi-Head Cross-Attention (`--entity-obs <E,K,D>`):** 4-wide SIMD-coalesced (`half4`/`float4` + `simd_shuffle_xor`) FlashAttention-style masked Multi-Head Cross-Attention + Masked Mean Pool (`[ego | attn_ctx | mean_pool]`) over variable active entities (`0..32` slots, last feature `> 0.5` = presence mask). Automatically preserves permutation invariance and presence flags under `--obs-rms` (`skip_from = ego_dim`). Solves multi-object shuffled rescue sandboxes at up to **3.59M SPS** (`100.0%` clear rate) and achieves **87.4% vs 31.6% (`2.77×`) zero-shot generalization** to unseen object counts!
  - **Unified memory** lets CPU workers and Metal kernels use shared buffers for the samples and gradients they exchange. GPU-only tensors can stay in private storage.
  - **Pipelined rollouts** overlap command encoding with GPU work. Self-play alternates between two opponent networks, so updating an opponent does not block the current rollout.
  - **Backbones** include recurrent MinGRU with highway connections and feed-forward MLPs. Select one with `--arch mingru` or `--arch mlp`.
- **Production RL Ergonomics & Hard-Task Suite (Built-In, Zero External Libraries):**
  - **Adaptive-KL Learning Rate (`--target-kl <float>`):** IsaacGym/`rsl_rl`-style adaptive LR schedule that automatically brakes learning rate on KL spikes (such as curriculum jumps or continuous physics instability) and accelerates when updates are conservative.
  - **Race-Free Auto-Save Best (`--save-best <ckpt>`) & Zero-Alloc Structured JSONL Logger (`--log <metrics.jsonl>`):** Continuously snapshots the best post-curriculum checkpoint and streams per-iteration SPS, GPU timings, losses, KL, LR, curriculum difficulty, Elo, and custom metrics to JSONL with zero hot-loop heap allocations.
  - **One-Command Plugin Scaffolder (`--init-env <name> [--metal|--c11]`):** Generates a ready-to-train pure-GPU `.metal` or ABI v3 C11 `.c` plugin template complete with `mp_env_render` and custom telemetry.
  - **Bounded `tanh`-Squashed Continuous Control (`--squash-actions`):** Exact symmetric Jacobian log-prob across Metal rollout, PPO, BC, and JS/C11 runtimes — hitting **4.12M SPS** (`58.66` return) on continuous thruster tracking and **4.08M SPS** (`99.4%` wind survival, `4.53` waypoints/flight) on 2D Planar Quadrotor racing!
  - **Asymmetric Actor-Critic / CTDE (`critic_obs_dim > 0`):** Decoupled 2-layer SGM-fused privileged critic MLP with online GPU Welford `c_rms`; `--export-infer` automatically strips privileged state for local-obs deployment.
  - **Demo Recording → Behavior Cloning (`--bc`) → KL-Anchored PPO (`--kl-ref`):** Record trajectories (`--record-demos`), pretrain on GPU in **0.035–0.55s**, and fine-tune with analytical reverse-KL anchoring (`--kl-coef`).
  - **Automatic Curriculum (`--curriculum <metric|return>`):** Dynamically ramps `difficulty ∈ [0, 1]` inside both C11 and Metal plugins whenever your tracked metric clears `--curr-target`.
- **Hybrid Hardware-Wall Spatial Conv2D (`--obs-shape C,H,W`):** Combines zero-`im2col` threadgroup-SRAM-tiled `3×3` Conv2D during rollout with **MPS-GEMM-backed Conv2D (`im2col` + `MPSMatrixMultiplication` + `col2im`)** during training — hitting **551K SPS** (`Conv2D+MLP-1`) and **`30.0` mean food (`30.4` peak)** on `snake`.
- **Multi-Agent Self-Play & Heterogeneous Co-Evolution:**
  - **PFSP Self-Play League (`--self-play`):** Static pre-allocated opponent snapshot pool with Prioritized Fictitious Self-Play, anchored Elo (`1000`), and head-to-head `--eval-opp` (**9.95M SPS** on 1v1 Sumo Dash!).
  - **Heterogeneous Multi-Policy Co-Evolution (`--num-policies K`):** Co-train `K = 2..4` completely independent policies in contiguous GPU/CPU slices (**6.94M SPS** on 2-policy Predator vs Prey!).
- **Live Plugin Visual Debugger & Interactive HTML5 Replay Inspector:**
  - Optional `mp_plugin_render` (C11 ABI v3) and `mp_env_render` (Metal `.metal`) 64×64 RGBA framebuffer hooks stream live frames over SSE directly to `--web <port>`.
  - `--record-eval <out.html|out.json>` emits a self-contained **HTML5 Canvas Replay Inspector** comparing Best vs Worst episodes with scrubber, critic `V(s)`, cumulative return, MinGRU `||h||`, actions, and legal masks.
- **Drop-in Environment Plugins (ABI v3 & Runtime-Compiled `.metal`, Zero Engine Edits):**
  - `--env-lib <path.dylib>`: Zero-copy UMA C11 plugin ABI (`envs/plugin_abi.h`) supporting multi-agent teams, action masking, CTDE `critic_obs`, `difficulty`, live RGBA `mp_plugin_render`, spatial obs shapes, and up to 4 custom telemetry metrics.
  - `--env-metal <path.metal>`: Runtime-compiled pure-GPU Metal plugin with automatic FP16/FP32 obs (`mp_obs_t`), `@mp_env entity_obs=E,K,D` auto-detection, CTDE (`mp_write_cobs`), masks (`mp_write_mask`), `mp_env_render`, and custom telemetry (`gpu_record_episode_m`).
- **SIMD-Accelerated Train-to-Deploy in One Command:** Sub-second evaluator (`--eval`, up to **12.61M eval SPS**), v4 inference export (`--export-infer` / `--convert` to `.json` or `.mpw` with Conv2D + Entity Cross-Attention + MinGRU/MLP), and zero-dependency runtimes in **JavaScript/ESM** ([runtime/puffernet.js](runtime/puffernet.js)) and **ARM NEON + AVX2 single-header C11** ([runtime/puffernet.h](runtime/puffernet.h)) with 1–2 ULP vectorized `exp/sigmoid/tanh` and 4×4 register-blocked batched `mp_infer_step_batch` — reaching **1.63M steps/s on a single Apple M4 CPU core (`39.8×` vs scalar C11)** and **365K steps/s (`2.74 µs/step`)** for full 4-head Entity Cross-Attention!
- **Build requirements** include Apple Clang with C++20, Metal, MetalPerformanceShaders, Foundation and Accelerate. The optional benchmark and analysis tools use Python 3.10 or later with the standard library.

---

## Repository Layout

```text
metalpuffer/
├── Makefile                    # Builds the trainer, Metal shaders and example plugins
├── README.md                   # Architecture, plugin guide, CLI flags, Apple M4 benchmarks
├── bench/                      # Benchmark harness, test suite, run logs and self-play results
├── shaders/
│   ├── common.h                # Shared structs, ActionSpec/Conv/Entity/FlashPPO/RND/TD3 params, PCG32 RNG
│   ├── physics2d.h             # Dual Metal + C11 2D rigid-body & fluid physics (circles, AABBs, springs, currents, raycasts)
│   ├── xpbd.h                  # Dual Metal + C11 articulated XPBD (capsules, hinges, joint limits, torques, frictional ground)
│   ├── xpbd3.h                 # MetalHuman floating 3D capsule trees, motors, joint limits and ground friction
│   ├── puffernet.metal         # SRAM rollout, Zero-MPS SGM fwd/bwd/Split-K, Entity Self-Attn + Cross-Attn, Conv2D, MinGRU
│   ├── ppo.metal               # FlashPPO SRAM mega-kernel, GAE, PPO/KL/BC, GPU RND curiosity, FastTD3 kernels, AdamW
│   └── envs.metal              # Pure GPU-resident built-ins: squared, snake, breakout + custom telemetry helper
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
│   ├── gpu_walker2d.metal      # Pure-GPU MuJoCo-style Bipedal Walker (`#include "xpbd.h"`, 7 bodies, 6 motors, continuous_tanh(6))
│   ├── metalhuman/             # 3D solver and independent MuJoCo checks
│   ├── gpu_coop_raft.metal     # Pure-GPU 2-agent Cooperative Rigid-Body Rafting (`#include "physics2d.h"` + Entity Self-Attn!)
│   ├── gpu_sandbox_coop.metal  # Pure-GPU Multi-Object Shuffled Cargo Rescue (entity_obs=8,8,8 + Curriculum + RGBA render)
│   ├── gpu_quadrotor.metal     # Pure-GPU 2D Planar Quadrotor Hover & Waypoint Racing (continuous_tanh(2) + Wind + RGBA render)
│   ├── gpu_pointmass.metal     # Continuous 2D thruster + drift currents + RGBA render (.metal)
│   ├── gpu_duel_arena.metal    # Pure-GPU 1v1 "Sumo Dash Arena" + Self-Play + Masking + RGBA render (.metal)
│   └── gpu_predator_prey.metal # Pure-GPU 1v1 Asymmetric Predator vs Prey (--num-policies 2) + pillar + RGBA render (.metal)
└── src/
    ├── main.mm                 # CLI parser, --init-env scaffolder, --algo ppo|td3, --bc / --eval / --convert / --dist-*
    ├── arena.hpp               # Static contiguous Shared & Private (GPU-compressed) bump allocators + Blit clear
    ├── metal_ctx.hpp           # MTLDevice, 134 pipelines, ActionSpec/ConvSpec/EntitySpec, `#include "physics2d.h"` plugin loader
    ├── rnd.hpp                 # Native GPU Random Network Distillation (RND) intrinsic curiosity module (Zero-MPS FP16)
    ├── td3.hpp / td3.mm        # Native Off-Policy GPU FastTD3 engine (Private replay, Twin-Q, Polyak EMA, --save/--save-best/--load/--log/--export-infer)
    ├── dist.hpp                # Zero-dependency POSIX TCP multi-Mac engine (Sync Local-SGD / DiLoCo + exact Chan Welford + Async PBT)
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

---

## Training examples

### 1. Permutation-Invariant Entity Cross-Attention (`--entity-obs <E,K,D>`) & Zero-Shot Generalization
For multi-object sandboxes, games, and swarms where objects appear/disappear or change slot order, pack observations as `[ego (ego_dim) | entity_0 (ent_dim) | ... | entity_{K-1} (ent_dim)]` with the last feature of each entity slot as its active mask (`1.0` active, `0.0` inactive). Declare `@mp_env entity_obs=8,8,8` in a `.metal` plugin or pass `--entity-obs 8,8,8`:

```bash
# Multi-Object Shuffled Cargo Rescue: 1.91M SPS, 20M steps in 10.48s -> diff 1.00, 100.0% clear (5.00/5 crates!)
./metalpuffer --env-metal examples/gpu_sandbox_coop.metal --arch mlp --layers 1 --hidden 128 \
  --entity-embed 32 --entity-heads 4 --num-envs 4096 --bptt 32 --epochs 1 --minibatches 4 \
  --obs-rms --symlog --target-kl 0.015 --curriculum clear_rate --curr-target 0.75 --curr-step 0.25 \
  --total-steps 20000000 --save-best sandbox_best.ckpt --log sandbox.jsonl --export-infer sandbox.mpw

# Evaluate at max difficulty (5 crates + 3 drifting hazards, randomly shuffled across 8 slots) + Replay Inspector
./metalpuffer --env-metal examples/gpu_sandbox_coop.metal --eval sandbox_best.ckpt \
  --difficulty 1.0 --episodes 500 --record-eval sandbox_replay.html

# Compare against flat MLP baseline by explicitly disabling entity attention (--entity-obs 0,0,0)
./metalpuffer --env-metal examples/gpu_sandbox_coop.metal --entity-obs 0,0,0 --arch mlp --layers 1 \
  --num-envs 4096 --bptt 32 --obs-rms --symlog --target-kl 0.015 --total-steps 16000000
```

### 2. 2D Planar Quadrotor Physics + Adaptive-KL (`--target-kl`) + `--save-best` + `--log` + `--init-env`
In [examples/gpu_quadrotor.metal](examples/gpu_quadrotor.metal), a dual-rotor quadrotor fights gravity (`9.81 m/s²`), pitch dynamics, and curriculum wind gusts up to `±2.6 m/s²`. `--target-kl 0.015` automatically brakes learning rate on curriculum transitions and re-accelerates once stabilized:

```bash
# 4.08M SPS, 24M steps in 5.90s -> diff 1.00, 99.4% wind survival, 4.53 waypoints/flight!
./metalpuffer --env-metal examples/gpu_quadrotor.metal --arch mlp --layers 1 --hidden 128 \
  --num-envs 4096 --bptt 32 --epochs 2 --minibatches 4 --obs-rms --symlog --squash-actions \
  --target-kl 0.015 --curriculum waypoints --curr-target 2.5 --curr-step 0.25 \
  --lr 3e-3 --ent-coef 0.005 --total-steps 24000000 \
  --save-best quad_best.ckpt --log quad.jsonl --export-infer quad.mpw

# Evaluate under max wind gusts (diff=1.0) + interactive HTML5 Replay Inspector
./metalpuffer --env-metal examples/gpu_quadrotor.metal --eval quad_best.ckpt \
  --difficulty 1.0 --episodes 500 --record-eval quad_replay.html

# Scaffold your own drop-in GPU (.metal) or C11 (.c) environment in 1 second:
./metalpuffer --init-env my_sim          # Creates ready-to-train my_sim.metal (with mp_env_render)
./metalpuffer --init-env my_sim --c11    # Creates ready-to-compile ABI v3 my_sim.c
```

### 3. Asymmetric CTDE + Auto-Curriculum + Single-CmdBuf `MTLSharedEvent` Ping-Pong (`--env-lib`, ABI v3)
Include `envs/plugin_abi.h` and export `mp_plugin_spec`, `mp_plugin_init`, `mp_plugin_step`, and optional `mp_plugin_render`. In [examples/ocean_coop_gather.c](examples/ocean_coop_gather.c), the Actor sees 18 local ego-relative features while the CTDE Critic sees 22 privileged global features, `--curriculum rescue_rate` ramps ocean currents past solo-towing strength, and `MTLSharedEvent` single-command-buffer ping-pong drives **1.37M SPS** (MLP-1) / **743K SPS** (MinGRU):

```bash
make examples
# 1.37M SPS on CPU C11 plugin (6M steps in 4.41s, diff 0.00 -> 1.00, 1.000 rescue rate!)
./metalpuffer --env-lib examples/ocean_coop_gather.dylib --arch mlp --layers 1 \
  --num-envs 2048 --bptt 32 --epochs 2 --minibatches 4 --obs-rms --symlog \
  --curriculum rescue_rate --curr-target 0.85 --curr-step 0.25 \
  --total-steps 6000000 --save coop_ctde.ckpt --export-infer coop_ctde.mpw

# Evaluate at max difficulty (1.0) and export an interactive HTML5 Replay Inspector
./metalpuffer --env-lib examples/ocean_coop_gather.dylib --eval coop_ctde.ckpt \
  --difficulty 1.0 --episodes 500 --record-eval coop_replay.html
```

### 4. Squashed Continuous Control → Demo Record → Behavior Cloning → KL-Anchored PPO
Train bounded `tanh`-squashed continuous policies (`--squash-actions`), record trajectories (`--record-demos`), pretrain a fresh policy with GPU Behavior Cloning (`--bc`), and fine-tune with reverse-KL anchoring (`--kl-ref` + `--kl-coef`):

```bash
# 1. Train squashed continuous policy (4.12M SPS, 16M steps in 3.92s -> 58.66 return!)
./metalpuffer --env-metal examples/gpu_pointmass.metal --arch mlp --layers 1 \
  --squash-actions --obs-rms --symlog --ent-coef 0.001 --num-envs 4096 --bptt 32 \
  --epochs 2 --minibatches 4 --total-steps 16000000 --save pm_tanh.ckpt --export-infer pm_tanh.mpw

# 2. Record MPDM demonstrations + HTML5 Replay Inspector
./metalpuffer --env-metal examples/gpu_pointmass.metal --squash-actions --eval pm_tanh.ckpt \
  --episodes 256 --record-demos pm_demos.bin --record-eval pm_replay.html

# 3. Behavior Cloning from scratch on GPU (< 0.5s)
./metalpuffer --bc pm_demos.bin --arch mlp --layers 1 --bc-epochs 30 --bptt 32 \
  --lr 3e-3 --ent-coef 0.0 --obs-rms --symlog --save pm_bc.ckpt

# 4. KL-Anchored PPO fine-tuning (anchored to BC reference)
./metalpuffer --env-metal examples/gpu_pointmass.metal --arch mlp --layers 1 \
  --squash-actions --obs-rms --symlog --ent-coef 0.001 --load pm_bc.ckpt --kl-ref pm_bc.ckpt \
  --kl-coef 0.02 --num-envs 4096 --bptt 32 --epochs 1 --lr 1e-3 --total-steps 8000000 --save pm_kl.ckpt
```

### 5. Self-play (`--self-play`) and multi-policy training (`--num-policies K`)
```bash
# Symmetric 1v1 self-play against a pool of saved opponents
./metalpuffer --env-metal examples/gpu_duel_arena.metal --arch mlp --layers 1 --self-play \
  --num-envs 4096 --bptt 32 --epochs 1 --minibatches 4 --total-steps 16000000 \
  --save duel.ckpt --export-infer duel.mpw

# Asymmetric 1v1 Predator vs Prey Co-Evolution (6.94M SPS, 16M steps in 2.32s, 2 independent policies)
./metalpuffer --env-metal examples/gpu_predator_prey.metal --arch mlp --layers 1 --num-policies 2 \
  --num-envs 4096 --bptt 32 --epochs 1 --minibatches 4 --total-steps 16000000 \
  --save tag.ckpt --export-infer tag.json

# Head-to-head eval (Predator = tag.ckpt vs Prey = tag.ckpt.p1) + Replay Inspector
./metalpuffer --env-metal examples/gpu_predator_prey.metal \
  --eval tag.ckpt --eval-opp tag.ckpt.p1 --episodes 500 --record-eval tag_replay.html
```

### 6. Ultra-High-SPS Built-In GPU Training & Hybrid Conv2D (`--obs-shape C,H,W`)
```bash
# Short single-agent run with a 64-unit MLP
./metalpuffer --env squared --arch mlp --layers 1 --hidden 64 --backend gpu \
  --num-envs 8192 --bptt 16 --epochs 1 --minibatches 4 --total-steps 16000000

# 4.23M SPS on breakout (MLP-1 H=128, 24M steps in 5.70s -> 20.18 return!)
./metalpuffer --env breakout --arch mlp --layers 1 --backend gpu \
  --num-envs 4096 --bptt 32 --epochs 2 --minibatches 4 --total-steps 24000000

# 551K SPS Conv2D+MLP-1 (or 30.0 food/ep with Conv2D+MinGRU ep=2) on snake
./metalpuffer --env snake --backend gpu --obs-shape 3,12,12 --arch mlp --layers 1 --symlog \
  --num-envs 4096 --bptt 32 --epochs 1 --minibatches 4 --total-steps 16000000 \
  --save snake_conv.ckpt --export-infer snake_conv.mpw
```

### 7. Multi-Mac Distributed Metal Clusters (Thunderbolt 4/5 Bridge, 10GbE, or LAN)
Plug a Thunderbolt 4/5 cable between Macs (macOS automatically creates a 40–80 Gbps `bridge0` link-local network, e.g. `169.254.x.x` — check with `ifconfig bridge0`), or use any LAN IP. Because RL policies are tiny (`20–200 KB`), AllReduce takes **`< 0.5 ms`** with zero MPI/NCCL dependencies:

```bash
# Mode 1: Synchronous Local-SGD / DiLoCo-PPO (exact pooled Chan Welford obs_rms + optional outer momentum)
# Mac 0 (Master + Worker):
./metalpuffer --env-metal examples/gpu_quadrotor.metal --arch mlp --layers 1 --hidden 128 \
  --num-envs 4096 --bptt 32 --obs-rms --symlog --squash-actions --target-kl 0.015 \
  --dist-master 169.254.1.1:29500 --dist-rank 0 --dist-world 2 --sync-every 4 --dist-momentum 0.5 \
  --total-steps 24000000 --save quad_cluster.ckpt

# Mac 1 (Worker — start in any order; auto-retries connect for 15s):
./metalpuffer --env-metal examples/gpu_quadrotor.metal --arch mlp --layers 1 --hidden 128 \
  --num-envs 4096 --bptt 32 --obs-rms --symlog --squash-actions --target-kl 0.015 \
  --dist-master 169.254.1.1:29500 --dist-rank 1 --dist-world 2 --sync-every 4 --dist-momentum 0.5 \
  --total-steps 24000000

# Mode 2: Asynchronous Heterogeneous PBT (mix M4 Max + M4 + M2 at full speed with ZERO barrier stalls!)
# Mac 0 (fast M4 Max): --num-envs 8192 --dist-mode pbt --dist-master 169.254.1.1:29500 --dist-rank 0 --dist-world 2 --sync-every 4
# Mac 1 (base M4/M2):  --num-envs 2048 --dist-mode pbt --dist-master 169.254.1.1:29500 --dist-rank 1 --dist-world 2 --sync-every 4
```

### 8. Deploy Anywhere (Browser / Node.js / ARM NEON & AVX2 C11)
Export directly during training (`--export-infer model.json` or `model.mpw`) or convert any saved v7/v8 checkpoint offline (`./metalpuffer --convert model.ckpt model.mpw`). CTDE models automatically export the actor-only local-obs network, and Entity Cross-Attention models export seamlessly to v4 `.mpw` / `.json`:

```js
// Browser or Node.js (zero dependencies, supports MinGRU, MLP, Conv2D & Entity Cross-Attention v1–v4)
import { PufferNet } from './runtime/puffernet.js';

const net = PufferNet.fromJSON(await fetch('./sandbox.json').then(r => r.json()));
// Or binary v4: const net = PufferNet.fromMPW(await fetch('./sandbox.mpw').then(r => r.arrayBuffer()));
const state = net.createState();
const { actions, value } = net.step(obsFloat32, state, {
  done: false,
  deterministic: true,
  mask: legalMaskUint8, // optional: 1=legal, 0=illegal
});
```

```c
// Any C11 app (ARM NEON / AVX2 / Scalar fallback — only libc + libm)
#include "runtime/puffernet.h"

MPInferNet net;
MPInferState st;
MPInferOut out;
mp_infer_load_mpw("sandbox.mpw", &net);
mp_infer_state_init(&net, &st, 42ULL);

// Single-agent (1.61 us/step MLP-1 | 2.74 us/step 4-Head Entity Attn | 5.16 us/step MinGRU on M4)
mp_infer_step_masked(&net, &st, obs, legal_mask, /*done=*/0, /*deterministic=*/1, &out);

// High-throughput 4x4 NEON SGEMM batched inference (0.61 us/agent = 1.63M steps/s on 1 core!)
mp_infer_step_batch(&net, states, obs_batch, masks_batch, dones_batch, /*B=*/64, /*det=*/1, outs_batch);
```

### 9. FlashPPO SRAM Training, GPU FastTD3, RND Curiosity, `physics2d.h` Rafting & POSIX `shm` Bridge
```bash
# FlashPPO SRAM-Fused Training (auto-engaged for H=64, L=1 MLP FP16):
# Duel Arena with same-iteration updates. Prefix with MP_CPU_LAG=1 to measure deferred updates.
./metalpuffer --env-metal examples/gpu_duel_arena.metal --self-play --arch mlp --layers 1 --hidden 64 \
  --num-envs 8192 --bptt 16 --epochs 1 --minibatches 2 --total-steps 300000000 --no-tui

# Squared with FlashPPO, then the same environment with RND curiosity
./metalpuffer --env squared --arch mlp --layers 1 --hidden 64 --num-envs 16384 --bptt 16 --epochs 1 --minibatches 1 --total-steps 400000000 --no-tui
./metalpuffer --env squared --arch mlp --layers 1 --hidden 64 --rnd-coef 0.002 --num-envs 8192 --bptt 16 --epochs 1 --minibatches 2 --total-steps 20000000 --no-tui

# Native Off-Policy GPU FastTD3 (Static GPU-Private Replay Buffer + Twin-Q + Polyak EMA):
# 1.51M SPS on pointmass (4M steps in 2.65s -> 54.71 ret, pk 57.77!)
./metalpuffer --algo td3 --env-metal examples/gpu_pointmass.metal --hidden 128 \
  --num-envs 1024 --bptt 4 --td3-updates 1 --batch-size 1024 --replay-size 524288 --tau 0.02 --lr 1e-3 --total-steps 4000000 --no-tui
# 820K SPS on 2D Planar Quadrotor (6M steps in 7.32s -> 30.91 ret, 3.25 waypoints, 98.6% alive!)
./metalpuffer --algo td3 --env-metal examples/gpu_quadrotor.metal --hidden 128 \
  --num-envs 1024 --bptt 4 --td3-updates 2 --batch-size 1024 --replay-size 524288 --tau 0.02 --lr 1e-3 --explore-noise 0.2 --total-steps 6000000 --no-tui

# 2-Agent Cooperative Rigid-Body River Rafting (`#include "physics2d.h"` + Entity Self-Attention Transformer):
# 540K agent-SPS (3.24M entity-token Transformer steps/s, 1.08M physics substeps/s -> 74.2% clear, pk 79.3%!)
./metalpuffer --env-metal examples/gpu_coop_raft.metal --entity-self-attn --arch mlp --layers 1 --hidden 64 \
  --num-envs 4096 --bptt 16 --epochs 2 --minibatches 4 --lr 3e-3 --total-steps 10000000 --no-tui

# Zero-Copy POSIX shm Bridge to ANY External Simulator (Pure Python 3 Stdlib Client — 189K SPS!):
make examples
python3 runtime/mp_shm_client.py --name mp_shm --num-envs 64 &
MP_SHM_NAME=mp_shm ./metalpuffer --env-lib examples/shm_bridge.dylib --arch mlp --layers 1 --hidden 64 \
  --num-envs 64 --bptt 16 --epochs 2 --minibatches 2 --lr 3e-3 --total-steps 250000 --no-tui
```

### 10. Articulated XPBD Robotics (`shaders/xpbd.h`) + Bipedal Walker2D, FastTD3 Deploy, v5 Runtimes
[shaders/xpbd.h](shaders/xpbd.h) is a dual-compiled (Metal + C11) **Extended Position-Based Dynamics** library for articulated 2D robots: capsule rigid bodies with orientation stored as a unit complex number (no libm trig in the hot path), rigid hinges, hard joint limits, joint torques/damping, frictional ground contact with a depenetration guard, and substepped integration. CPU and GPU produce **bit-identical** trajectories (`max_diff = 0.000e+00` over 600 substeps). [examples/gpu_walker2d.metal](examples/gpu_walker2d.metal) builds a MuJoCo-Walker2d-style biped (7 bodies, 6 motors, gear 100, 10 substeps per 50 Hz control step):

```bash
# PPO: 60M steps in 14.5 s (4.14M SPS = 41M articulated physics substeps/s) -> runs 44 m / episode, 87% survival
./metalpuffer --env-metal examples/gpu_walker2d.metal --arch mlp --layers 1 --hidden 128 \
  --num-envs 4096 --bptt 32 --epochs 2 --minibatches 4 --obs-rms --symlog --squash-actions \
  --ent-coef 0.0 --lr 3e-4 --target-kl 0.01 --total-steps 60000000 --save-best walker.ckpt

# Deterministic eval (500 eps): return 2858 +/- 340, 47.5 m per 10 s episode, 92.2% full-episode survival
./metalpuffer --env-metal examples/gpu_walker2d.metal --eval walker.ckpt --episodes 500 --record-eval walker_replay.html

# Off-policy FastTD3 now has the full lifecycle (--save / --save-best / --load / --log / --export-infer / --eval):
./metalpuffer --algo td3 --env-metal examples/gpu_walker2d.metal --hidden 128 --num-envs 1024 --bptt 4 \
  --td3-updates 2 --replay-size 1048576 --tau 0.02 --lr 1e-3 --obs-rms --total-steps 8000000 \
  --save-best walker_td3.ckpt --export-infer walker_td3.mpw
```

**Entity Self-Attention deploys everywhere:** `--export-infer` / `--convert` now write `.mpw`/`.json` **v5** carrying the self-attention block, and both [runtime/puffernet.js](runtime/puffernet.js) and [runtime/puffernet.h](runtime/puffernet.h) execute it (`.mpw` vs `.json` diff `1.2e-09`, slot-permutation diff `3.0e-08` in C11 / `0` in JS, `5.65 µs/step` on one M4 core for the `coop_raft` Transformer policy).

**FlashPPO-128 (measured, opt-in):** `flash_ppo_train_h128_f16` (512 threads, 26.75 KB SRAM, register-pinned `dW`) is gradient-exact (`relL2 4.3e-04 / 2.5e-04`) but at `H=128` training is compute-bound, so removing DRAM traffic only ties the unfused path (`22.8 ms` vs `22.1 ms` train on breakout). It stays opt-in via `MP_FLASH128=1`; `H=64` FlashPPO (memory-bound) remains always-on.

---

## Architecture

### 1. Static Contiguous Private & Shared UMA Arenas (`src/arena.hpp`)
256-byte-aligned bump-allocated arenas are finalized once at startup with zero runtime allocations:
- **`MTLResourceStorageModePrivate` (GPU-only, lossless memory compression):** `weights_fp16`, `grads_fp32`, `opt_m`, `opt_v`, `activations`, GPU `rollout` slots, and GPU `env_states` (when `--web` is off). Cleared on GPU via `MTLBlitCommandEncoder`.
- **`MTLResourceStorageModeShared` (Zero-copy CPU/GPU UMA):** Master `weights_fp32` (for instant checkpointing/self-play snapshots), `obs_rms`/`c_rms`, `EpisodeStatsBuf`, `perm_tensor`, `PpoMetricsBuf`, and CPU plugin I/O slices.
- **Single-Kernel Global L2 Clip + AdamW + FP16 Shadow Sync:** Executes over flat `total_params` in **`0.010–0.017 ms`** on Apple M4.

### 2. Zero-MPS Hardware-Matrix PufferNet & SRAM-Pinned Rollout (`src/network.mm`, `shaders/puffernet.metal`)
- **SRAM-Pinned "Zero-DRAM Mega-Kernel" Rollout (`sgm_mlp_fused_rollout_h64/h128_f16`):** Keeps all intermediate activations strictly inside 13 KB threadgroup SRAM (2 TGs/core on M4), fusing inline `obs_rms` + Encoder + $L\times$MLP + Actor/Critic + PCG32 sampling (or critic bootstrap) into **1 kernel per timestep** with zero DRAM round-trips (**0.93 ms** for 131,072 steps @ `H=64` = **141M rollout SPS**, **130.8M eval SPS**).
- **Zero-MPS All-Simdgroup Training Forward & Backward:** Replaces `MPSMatrixMultiplication` across all FP16 MLP, Entity Cross-Attention, CTDE Critic, and MinGRU layers with custom 8-simdgroup kernels inside **one `MTLComputeCommandEncoder` per pass**:
  - `sgm_64x64_bias_silu_f16` / `sgm_64x64_linear_f16` + single-pass `heads_train_fwd_f16` (reads `X` once for both Actor & Critic).
  - Split-K fused `dW + db` (`sgm_splitk_dw_db_f16` 32×32 for tall-skinny matrices & `sgm_64x64_dw_db_f16` 64×64 for square/wide layers) — eliminates MPS core starvation on small/skinny RL matrices (**3.67×–4.09× faster** Entity Attention training).
  - Fused `dX + Accum + SiLU_bwd` (`sgm_64x64_dx_f16` modes 0–3) + single-pass `heads_train_dx_f16` — eliminates all standalone `bias_silu_bwd` and `reduce_bias` passes in MLP/Entity/CTDE backward.
- **SIMD-Coalesced Entity Multi-Head Cross-Attention (`entity_mha_fwd/bwd[_f16]`):** 1 thread per `half4`/`float4` channel (128-byte coalesced cacheline bursts across contiguous lanes) with sub-simdgroup `simd_shuffle_xor` dot products (zero threadgroup barriers, zero register spills) + masked mean pooling (`[ego | attn_ctx | mean_pool]`). Leaves entity feature columns un-normalized under `--obs-rms` (`skip_from = ego_dim`) to guarantee exact slot-permutation invariance and untouched `0/1` presence masks across Metal, C11, and JS.
- **Mixed-Precision Design (`--fp16` default, `--fp32` toggle):** Activations and hidden states use `float16`; master weights, `log_std`, `obs_rms`/`c_rms`, AdamW moments, GAE, PPO/KL/BC ratios, and Split-K `dW`/`db` accumulations remain in `float32`.
- **Dual Backbone (`--arch mingru | mlp`) + Hybrid Conv2D + CTDE:** Choose fused `[MinGRU + Highway]` (`W_blk [3*H, H]`) for recurrent memory or `--arch mlp` (`W_blk [H, H]`) for maximum Markov throughput, with optional Entity Cross-Attention or SRAM-tiled/MPS-GEMM Conv2D and decoupled CTDE Critic.

### 3. Pipelined GPU training and CPU work sharing
- **`--backend gpu`** pipelines rollouts, advantage estimation and training. FlashPPO can split a minibatch across the CPU and GPU. A shared event tells the CPU when the inputs are ready. The trainer commits the gradient reduction once the CPU has written its contribution.
- CPU sharing requires an eligible FP16 FlashPPO network with one policy on one machine. It is disabled for `--async`, KL reference policies and distributed runs. The split adapts automatically or can be fixed with a fraction such as `MP_CPU_SHARE=0.2`.
- **`--backend cpu`:** Encodes all $T$ ping-pong half-A / half-B GPU policy slices + bootstrap into **one `MTLCommandBuffer`** synchronized with GCD P-core environment stepping via `MTLSharedEvent` (`waitUntilSignaledValue:timeoutMS:`), eliminating `2*T` per-step kernel-driver round-trips.
- **Zero-Copy Contiguous Minibatch Fast-Path:** When `--minibatches 1` on contiguous observations, aliases rollout tensors directly and uses hardware Blit DMA instead of scattered gather kernels.

---

## Build

```bash
make clean && make          # Build the trainer and compile the shaders
make examples               # Builds examples/ocean_coop_gather.dylib & examples/shm_bridge.dylib (ABI v3)
```

With Xcode's offline Metal compiler installed, `make` builds `default.metallib`. With only the Command Line Tools installed, `make` runs `./metalpuffer --compile-shaders` to validate the 134 compute pipelines through Metal's runtime compiler.

### Run the checks

```bash
./metalpuffer --test-grad
./metalpuffer --test-env
python3 -m unittest discover -s bench -p 'test_*.py' -v
```

To benchmark all three configurations, run the following commands with Low Power Mode off. Each build directory should contain its own binary, shaders and example environments.

```bash
out=$(mktemp -d)
bench/bench.sh -n 3 -o "$out" "current=$PWD"
python3 bench/summarize.py "$out" --md
```

Set `MP_PROFILE_KERNELS=1` for per-kernel GPU timings or `MP_CPU_SHARE_DEBUG=1` for the CPU split and wait times. Leave profiling off when comparing throughput.

---

## Verification & Benchmarks (Apple M4, 16 GB Unified Memory)

**Test Machine:** Apple M4 (4P + 6E CPU cores, 10-core Apple M4 GPU, 16.0 GB LPDDR5X Unified RAM, macOS Darwin 25.5.0 arm64, Apple Clang 21.0.0)

### 1. 26-Way Numerical Gradient Verification + FlashPPO + RND + FastTD3 + Entity+SA Invariance (`./metalpuffer --test-grad`)
Central finite differences (`eps = 1e-4`) computed in CPU `fp64` with mid-sequence `done = 1` resets and active PPO policy/value clipping across every differentiable kernel in the engine:

| Configuration | Precision | Worst Metric | Status |
|---|---|---:|:---:|
| **`flash_ppo_train_h64_f16` SRAM Mega-Kernel (`disc(5)` & `cont_tanh(3)`)** | FP16→FP32 | `grad_relL2 = 3.784e-04 / 3.133e-04`, `met ≤ 3.1e-05` | **PASS** |
| **`flash_ppo_train_h128_f16` Tiled Mega-Kernel (`disc(5)` & `cont_tanh(3)`)** | FP16→FP32 | `grad_relL2 = 4.343e-04 / 2.477e-04`, `met ≤ 1.2e-05` | **PASS** |
| **Native GPU FastTD3 (`Q1`, `Q2`, `Actor -Q1 + reg`)** | FP16→FP64 FD | `Q1 = 6.818e-04`, `Q2 = 1.082e-03`, `Actor = 1.030e-03` | **PASS** |
| **Native GPU RND Curiosity (`obs → 64 → 32` + Welford RMS)** | FP16 | `99.4%` MSE drop (`0.1389→0.00084`), **`467.9×` OOD ratio** | **PASS** |
| **`sgm_64x64_bias_silu_f16` multi-tile (`137×128×132`)** | FP16→FP32 | `max_pre = 4.303e-04`, `max_out = 3.724e-04` | **PASS** |
| **`sgm_64x64_dx_f16` fused accum+SiLU (`137×128×76`)** | FP16→FP32 | `max_err = 1.489e-04` | **PASS** |
| **`sgm_splitk_dw_db` (`32×32` & `64×64`, `sk=4..8`)** | FP16→FP32 | `max_dW = 9.970e-07`, `max_db = 4.356e-06` | **PASS** |
| **SRAM-Pinned Zero-DRAM Rollout (`H=64` & `H=128`, `L=2`)** | FP16→FP32 | `val ≤ 9.54e-07`, `lp ≤ 1.19e-07`, `0` mismatches | **PASS** |
| **Entity Permutation Invariance & Zero Mask Leak (Cross + Self-Attn)** | FP32 / FP16 | `perm = 1.455e-10 / 0.000e+00`, `leak = 0.000e+00` | **PASS** |
| **`entity_self_attn(ego=4, K=4×4, d=8, h=2) + mlp`** | FP32 / FP16 | `max_rel = 2.357e-05` / `rel_l2 = 1.059e-03` | **PASS** |
| **`entity_attn(ego=4, K=4×4, d=8, h=2) + mlp`** | FP32 / FP16 | `max_rel = 2.153e-05` / `rel_l2 = 2.092e-03` | **PASS** |
| **`mlp(L=2, H=16) + symlog` (`sgm` in FP16)** | FP32 / FP16 | `max_rel = 2.432e-05` / `rel_l2 = 1.032e-03` | **PASS** |
| `discrete(4)` | FP32 / FP16 | `max_rel = 1.240e-05` / `rel_l2 = 6.183e-04` | **PASS** |
| `multidiscrete(5,2,3)` | FP32 / FP16 | `max_rel = 1.674e-05` / `rel_l2 = 7.413e-04` | **PASS** |
| `continuous(3) + log_std` | FP32 / FP16 | `max_rel = 1.430e-05` / `rel_l2 = 6.938e-04` | **PASS** |
| `continuous_tanh(3) + Jacobian` | FP32 / FP16 | `max_rel = 1.808e-05` / `rel_l2 = 6.549e-04` | **PASS** |
| `mask + symlog + MD(5,2)` | FP32 / FP16 | `max_rel = 9.112e-06` / `rel_l2 = 7.149e-04` | **PASS** |
| `conv2d(2x4x4+4) + symlog` (MPS GEMM) | FP32 / FP16 | `max_rel = 3.593e-05` / `rel_l2 = 1.966e-03` | **PASS** |
| `ctde_critic(obs=8, cobs=12) + symlog` (`sgm` in FP16) | FP32 / FP16 | `max_rel = 1.772e-05` / `rel_l2 = 8.244e-04` | **PASS** |
| `kl_ppo + mask + MD(5,2)` / `kl_ppo + cont_tanh(3)` | FP32 / FP16 | `max_rel = 2.345e-05` / `rel_l2 = 1.993e-03` | **PASS** |
| `bc_loss + mask + MD(5,2)` / `bc_loss + cont_tanh(3)` | FP32 / FP16 | `max_rel = 4.744e-05` / `rel_l2 = 6.555e-04` | **PASS** |

### 2. Entity Cross-Attention vs Flat MLP — Zero-Shot Generalization (`gpu_sandbox_coop.metal`)
Both models trained **only at `difficulty = 0.0` (2 crates + 1 hazard randomly shuffled across 8 slots)** for 16M steps (`seed=42`, `--target-kl 0.015 --obs-rms --symlog`), then evaluated deterministically over 500 episodes on **unseen `difficulty = 1.0` (5 crates + 3 drifting hazards = all 8 slots active!)**:

| Model (`H=128, L=1`) | Steps to 98%+ Clear (`diff=0.0`) | In-Dist Eval (`diff=0.0`: 3 objects) | **Zero-Shot OOD Eval (`diff=1.0`: 8 objects!)** |
|---|---:|---:|---:|
| Flat MLP (`--entity-obs 0,0,0`) | `7.2M` steps | Return `11.79` · `2.00/2` crates · `100.0%` clear | Return `10.50` · `3.47/5` crates · **`31.6%` clear** |
| **Entity Cross-Attention (`d=64, h=4`)** | **`2.88M` steps (`2.5×` faster!)** | Return **`12.43`** · `2.00/2` crates · `100.0%` clear | Return **`21.42` (`+104%`)** · **`4.85/5` crates** · **`87.4%` clear (`2.77×`!)** |

### 3. Standalone C11 NEON Runtime Speedup & v4 Parity (`runtime/puffernet.h` `-Werror` vs `runtime/puffernet.js`)
Compiled strictly with `clang -std=c11 -O3 -Wall -Wextra -Werror`. Vectorized degree-6 NEON `exp4` / `sigmoid4` / `tanh4` matches IEEE-754 `libm` to **1–2 ULPs** (`exp4 rel = 2.53e-07`, `sigmoid4/tanh4 abs = 1.19e-07`):

| Model (`H=128` / Entity `H=64`) | Mode | Single-Core Latency | Single-Core Throughput | Speedup vs Scalar | Parity / Perm Diff | Mismatches |
|---|---|---:|---:|---:|---:|:---:|
| `MinGRU (L=2)` | Scalar C11 (baseline) | `24.26 µs/step` | `41,220 steps/s` | `1.0×` | — | — |
| `MinGRU (L=2)` | **NEON Single-Agent** | **`5.16 µs/step`** | **`193,753 steps/s`** | **`4.7×`** | `4.77e-07` | `0` |
| `MinGRU (L=2)` | **NEON Batched (`B=64`)** | **`2.49 µs/agent`** | **`401,518 steps/s`** | **`9.7×`** | `4.77e-07` | `0` |
| **`Entity-Attn (4H, d=64)`** | **NEON Single-Agent (v4)** | **`2.74 µs/step`** | **`365,000 steps/s`** | — | `perm = 1.49e-08` | `0` |
| `MLP (L=1)` | **NEON Single-Agent** | **`1.61 µs/step`** | **`621,601 steps/s`** | **`15.1×`** | `1.43e-06` | `0` |
| `MLP (L=1)` | **NEON Batched (`B=64`)** | **`0.61 µs/agent`** | **`1,629,494 steps/s`** | **`39.8×`** | `1.43e-06` | `0` |

Cross-runtime JS (`.json` vs `.mpw` v4) parity: `1.40e-08` (`Entity-Attn`, `perm = 0.00e+00`), `1.19e-07` (`MinGRU`), `4.77e-07` (`MLP`) — **0 action mismatches** across C11 NEON, JS `.mpw`, and JS `.json`.

### 4. CPU vs GPU Environment & `physics2d.h` Parity (`./metalpuffer --test-env`)
1,000-step env parity (64 envs, identical seeds & actions) + 200-step 3-body rigid/fluid/spring/AABB/raycast parity:
- `squared`: `obs_diff = 0.00e+00`, `rew_diff = 0.00e+00`, `done_diff = 0.00e+00`, `episodes = 1022/1022` — **PASS** (`1.36B–2.08B SPS` raw GPU @ 16,384 envs)
- `snake`: `obs_diff = 0.00e+00`, `rew_diff = 0.00e+00`, `done_diff = 0.00e+00`, `episodes = 3149/3149` — **PASS**
- `breakout`: `obs_diff = 0.00e+00`, `rew_diff = 0.00e+00`, `done_diff = 0.00e+00`, `episodes = 1102/1102` — **PASS** (`535M SPS` raw GPU @ 16,384 envs)
- `physics2d.h` (circles + AABB + fluid current + spring joint + lidar raycasts): `max_diff = 0.000e+00` — **PASS**
- `xpbd.h` (3-link torque-driven chain, hinges + limits + friction contacts, 600 substeps): `max_diff = 0.000e+00` — **PASS**

### 5. End-to-End RL Convergence, Throughput, Off-Policy FastTD3, Distributed & `--eval` Benchmarks (Apple M4)
For the first three rows, see the [M4 measurements](#flashppo-on-the-base-m4), [self-play study](bench/logs/h2h-b48/README.md) and [Breakout training study](bench/BREAKOUT_UNDER_1S.md). Each Breakout run scores the mean return of its last 512 completed episodes. The table reports the median of those ten means. Other rows report earlier measurements with their original settings.

| Benchmark | Arch / Mode / Features | Wall Time | Total SPS | Train Metric | Eval / Notes | NaNs |
|---|---|---:|---:|---|---|---:|
| Duel Arena self-play | FlashPPO, 8192 × 16, 300M, 2 minibatches | 4.49 s | **66.80M** | Mean Elo 1766 | 33.40M trained/s, 48 seeds | 0 |
| Squared | FlashPPO, 16384 × 16, 400M, 1 minibatch | 6.28 s | **63.71M** | Return 0.925 | 3 runs | 0 |
| Breakout | FlashPPO, 3840 × 24, 44M, 1 minibatch | **0.881 s** | **50.01M** | Return 20.572 | [10 cold runs](bench/BREAKOUT_UNDER_1S.md#cold-confirmation), min 20.201 | 0 |
| **`squared` + GPU RND Curiosity (`H=64`)** | **FlashPPO + Native GPU RND**, `rnd=0.002, 8192×16, 20M` | **1.06 s** | **18,849,756** | **0.925** (pk `0.926`) | Zero-MPS FP16 RND predictor + running Welford RMS | 0 |
| **`gpu_quadrotor.metal` (FlashPPO, `H=64`)** | **FlashPPO + Squashed Tanh + RMS + Symlog**, `8192×16, ep=2` | **0.65 s** | **18,710,222** | **38.57**, **`100.0%` alive**, **`5.15` wp** | **+40%** faster than unfused (`13.40M → 18.71M`) | 0 |
| **`squared` (GPU MLP-1, `H=128`)** | **SRAM-Pinned Rollout + Zero-MPS**, `8192×16, 16M, ep=1` | **1.63 s** | **9,911,232** | **0.925** (pk `0.926`, `len 7.5`) | `r=2.61ms`, `t=10.56ms` (**+29%** vs unfused) | 0 |
| **`gpu_predator_prey.metal` (Co-Evolve ×2)** | **SRAM-Pinned + 2 Policies**, `H=128, 4096×32, 8M, ep=1` | **0.88 s** | **9,228,957** | **2 independent nets** (`catch=0.992`) | **+33%** vs unfused SGM+MPS | 0 |
| **`gpu_quadrotor.metal` (`H=128`)** | **SRAM-Pinned + Squashed Tanh + RMS + Symlog**, `4096×32, ep=2` | **1.46 s** | **5,581,485** | **`100.0%` alive** (`diff→1.00`: `99.4%`, `4.53` wp) | **+37%** vs MPS backward (`4.08M` → `5.58M`) | 0 |
| **`gpu_sandbox_coop.metal` (Entity Attn)** | **Zero-MPS Split-K**, `d=32, H=64` / `d=32, H=128` (`ep=1`) | **2.25 s / 2.92 s** | **3,590,586 / 2,783,808** | **`99.4%–100.0%` clear**, `2.77×` OOD | `--entity-self-attn`: `489K` env-SPS (`3.91M` tok/s, **`100%`** clear!) | 0 |
| **Multi-Mac Distributed (Loopback Verified)** | `sync` (2R/4R + Chan RMS), `DiLoCo` (`β=0.5`), `pbt` (async 4K vs 2K) | **0.31–0.72 s** | **12.7M–25.6M cluster** | **`r0 == r1 == r2 == r3` bit-identical** | `sync=0.10–0.49ms`, **15 live PBT exploits**, 0 deadlocks | 0 |
| **`squared` (GPU MinGRU, `L=2 H=128`)** | **Zero-MPS FP16**, `8192×16, 4M, ep=1` | **2.08 s** | **1,949,826** | **0.924** (pk `0.925`, `len 7.6`) | Full recurrent MinGRU+Highway, 0 MPS calls | 0 |
| **`gpu_pointmass.metal` (Off-Policy FastTD3)** | **GPU FastTD3**, `H=128, 1024×4, replay=512K, 4M` | **2.65 s** | **1,507,621** | **54.71** (pk **`57.77`**!) | Private GPU replay + Twin-Q + pre-tanh reg | 0 |
| **`ocean_coop_gather.dylib` (CPU MLP-1)** | `MTLSharedEvent + CTDE(18/22) + Curriculum + MD(5,2)+mask, 2048×32, 6M` | **4.41 s** | **1,368,117** | **`diff: 0.00→1.00`**, **`rescue=1.000`** | **5.244** (pk `5.300`), **2.38×** speedup | 0 |
| **`gpu_quadrotor.metal` (Off-Policy FastTD3)** | **GPU FastTD3**, `H=128, 1024×4, replay=512K, 6M` | **7.32 s** | **820,051** | **30.91** (pk `31.48`), **`3.25` wp**, **`98.6%` alive** | 4× fewer env steps than PPO to master flight! | 0 |
| **`snake` Hybrid Conv2D (`MLP-1` / `MinGRU`)** | `MPS-GEMM Conv2D 3×12×12+16 + symlog, 4096×32, 16M, ep=1` | **29.24 s** | **551,371** | **22.459** (`MinGRU ep=2`: **29.977**, pk **`30.359`**!) | `MinGRU ep=1`: **471K SPS** (`23.84` food/ep) | 0 |
| **`gpu_coop_raft.metal` (`physics2d` + SA)** | **2-Agent Rigid-Body Rafting + Entity Self-Attn**, `4096×16, 10M` | **18.56 s** | **540,166** | **`1.72/2` rescued**, **`74.2%`** (pk **`79.3%`**) clear | `3.24M` entity-tok/s + `1.08M` physics substeps/s | 0 |
| **`shm_bridge.dylib` + `mp_shm_client.py`** | **Zero-Copy POSIX `shm` + Pure Python 3 Stdlib**, `64×16, 250K` | **1.33 s** | **188,953** | **25.14** (pk `25.33`), **`8.32` hits**, **`100%` hit rate** | Zero pip deps, zero serialization, clean unlink | 0 |
| **`gpu_walker2d.metal` (XPBD PPO)** | **xpbd.h Biped, 10 substeps/step, MLP-1 `H=128`**, `4096×32, 60M, ep=2` | **14.51 s** | **4,137,896** | **2679** (pk `2725`), **`44.2 m`**, **`87.1%` alive** | Eval: **`2858 ± 340`**, **`47.5 m`**, **`92.2%`** alive | 0 |
| **`gpu_walker2d.metal` (XPBD FastTD3)** | **GPU FastTD3**, `H=128, 1024×4, replay=1M, 8M` | **10.96 s** | **730,552** | **1123** (pk `1147`), `14.5 m`, `59.0%` alive | Off-policy baseline on the same robot | 0 |

---

## CLI Flag Reference

- **Environments, Plugins & Scaffolding:** `--env <squared|snake|breakout>`, `--env-lib <path.dylib>` (incl. `examples/shm_bridge.dylib`), `--env-metal <path.metal>` (supports `#include "physics2d.h"`), `--backend <gpu|cpu>`, `--init-env <name> [--metal|--c11]`
- **Algorithm, Curiosity & Off-Policy FastTD3:** `--algo <ppo|td3>`, `--rnd-coef <float>`, `--rnd-lr <float>`, `--replay-size <N>`, `--batch-size <N>`, `--tau <float>`, `--explore-noise <float>`, `--policy-noise <float>`, `--td3-updates <U>`, `--td3-warmup <N>`
- **Backbone & Precision:** `--arch <mingru|mlp>`, `--fp16` (default), `--fp32`, `--obs-rms`, `--symlog`, `--squash-actions`
- **Encoders & Rollout:** `--obs-shape <C,H,W>`, `--entity-obs <E,K,D>`, `--entity-self-attn`, `--entity-embed <Dm>`, `--entity-heads <nH>`, `--num-envs <N>`, `--bptt <T>`, `--hidden <H>`, `--layers <L>`, `--epochs <E>`, `--minibatches <M>`, `--total-steps <S>`, `--async`, `--seed <u64>`
- **Multi-Mac Distributed Cluster:** `--dist-master <host:port>`, `--dist-rank <r>`, `--dist-world <W>`, `--dist-mode <sync|pbt>`, `--sync-every <K>`, `--dist-momentum <beta>`
- **Imitation Learning & KL-Anchored PPO:** `--bc <demos.bin>`, `--bc-epochs <E>`, `--kl-ref <ckpt>`, `--kl-coef <float>`, `--record-demos <out.bin>`
- **Automatic Curriculum:** `--curriculum <metric|return>`, `--curr-target <float>`, `--curr-step <float>`, `--difficulty <float>`
- **Self-Play & Multi-Policy Co-Evolution:** `--self-play`, `--sp-pool <N>`, `--sp-every <I>`, `--num-policies <K>`, `--eval-opp <ckpt>`
- **PPO / Optimizer:** `--lr`, `--target-kl <float>`, `--gamma`, `--gae-lambda`, `--clip-coef`, `--vf-coef`, `--ent-coef`, `--max-grad-norm`, `--wd`, `--no-anneal`
- With `--opt muon`, `--muon-input-gains COUNTxGAIN,...` optionally scales encoder updates by input group. The counts must cover all inputs in order, with gains greater than zero and at most 4096. The default is one for every input. See the [Breakout recipe and transfer results](bench/learning/README.md#training).
- **Checkpoints, Logging, Eval, Replay & Export:** `--save <ckpt>`, `--save-best <ckpt>`, `--log <metrics.jsonl>`, `--load <ckpt>`, `--eval [ckpt]`, `--episodes <N>`, `--deterministic` / `--stochastic`, `--record-eval <out.html|out.json>`, `--export-infer <out.json|out.mpw>`, `--convert <ckpt> <out.json|out.mpw>`
- **Observability & Tuning:** `--sweep <trials>`, `--web <port>` (live Canvas + SSE plugin RGBA streaming), `--no-tui`, `--profile`
