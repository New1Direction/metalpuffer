<p align="center">
  <img src="assets/logo.png" width="220" alt="metalpuffer logo" />
</p>

<h1 align="center">metalpuffer</h1>

<p align="center">
  <strong>Native Apple Silicon Metal RL Engine</strong><br/>
  Zero-dependency C11 + Objective-C++ + MSL engine for Apple Silicon UMA, inspired by <a href="https://github.com/PufferAI/PufferLib">PufferLib</a>.
</p>

- **Up to 23.46M SPS Pure-GPU Single-Agent (`130.8M eval SPS`, `9.91M` @ `H=128`), 14.18M SPS Self-Play League, 13.40M SPS 2D Planar Quadrotor (`5.58M` @ `H=128`, `100%` survival), 9.29M SPS Breakout, 9.23M SPS 2-Policy Co-Evolution, 3.59M SPS Permutation-Invariant Entity Cross-Attention (`2.78M` @ `H=128`, `100%` clear rate + `2.77×` zero-shot OOD generalization), 1.37M SPS CPU C11 Plugin, and Native Multi-Mac Thunderbolt / TCP Clusters (Sync Local-SGD, DiLoCo-PPO & Async Heterogeneous PBT)** on a base **Apple M4 (10-core GPU, 16 GB RAM)**!
- **Hardware-Wall Metal Architecture (112 Compute Pipelines, Zero MPS in FP16 MLP/Entity/MinGRU):**
  - **SRAM-Pinned "Zero-DRAM Mega-Kernel" Rollout (`sgm_mlp_fused_rollout_h64/h128_f16`):** Fits entire inline `obs_rms` + Encoder + $L\times$MLP + Actor/Critic + PCG32 sampling (or bootstrap) inside **13 KB threadgroup SRAM** (2 full threadgroups/core on Apple M4) with **zero intermediate activation DRAM writes/reads** — cutting `squared` rollout time by **3.03×** (`2.82ms → 0.93ms`, **141M rollout SPS**, **23.46M end-to-end training SPS**, and **130.8M eval SPS**)!
  - **Zero-MPS All-Simdgroup Forward/Backward + Split-K Fused `dW+db` (`32×32` & `64×64`) + Fused `dX+SiLU_bwd` + Single-Pass Heads:** Eliminates `MPSMatrixMultiplication` Split-K starvation on tall-skinny RL matrices (`dW_ent`, `dW_kv`, `dW_actor`, `dW_critic`) and runs the ENTIRE FP16 forward pass and ENTIRE FP16 backward pass in **one `MTLComputeCommandEncoder` each** — accelerating Entity Cross-Attention training by **3.67×–4.09×** (`171.9ms → 46.88ms` @ `d=64`, **`3.59M SPS`** @ `d=32, H=64`, **`2.78M SPS`** @ `d=32, H=128`)!
  - **Zero-Dependency Multi-Mac Distributed Metal Cluster (`src/dist.hpp`, `--dist-*`):** Pure POSIX `TCP_NODELAY` networking built for **Thunderbolt 4/5 Bridge (40–80 Gbps)**, 10GbE, or LAN with zero MPI/NCCL/third-party deps:
    - **`--dist-mode sync` (Local-SGD & DiLoCo-PPO):** Broadcasts initial weights from Rank 0, AllReduces flat FP32 `weights_arena` every `--sync-every K` iterations (with optional DiLoCo outer momentum `--dist-momentum`), and pools `obs_rms`/`c_rms` **exactly** across Macs via incremental parallel Chan's Welford formula (**bit-identical weights & RMS verified across 2-rank & 4-rank clusters**).
    - **`--dist-mode pbt` (Async Heterogeneous Population-Based Training):** Non-blocking `poll()` coordinator thread on Rank 0 lets mixed Apple Silicon Macs (e.g. M4 Max + M4 + M2) train at full independent speed with **zero barrier stalls**, automatically exploiting top-rank weights and mutating `(lr, ent_coef, clip_coef)`.
  - **Permutation-Invariant Entity Multi-Head Cross-Attention (`--entity-obs <E,K,D>`):** 4-wide SIMD-coalesced (`half4`/`float4` + `simd_shuffle_xor`) FlashAttention-style masked Multi-Head Cross-Attention + Masked Mean Pool (`[ego | attn_ctx | mean_pool]`) over variable active entities (`0..32` slots, last feature `> 0.5` = presence mask). Automatically preserves permutation invariance and presence flags under `--obs-rms` (`skip_from = ego_dim`). Solves multi-object shuffled rescue sandboxes at up to **3.59M SPS** (`100.0%` clear rate) and achieves **87.4% vs 31.6% (`2.77×`) zero-shot generalization** to unseen object counts!
  - **GPU-Private Lossless-Compressed Arenas (`MTLResourceStorageModePrivate`):** Weights FP16 shadow, grads, AdamW moments, activations, Split-K partials, and GPU rollout tensors live in `StorageModePrivate` (eliminating CPU cache-coherency snooping and unlocking lossless GPU memory compression), while zero-copy `Shared` arenas carry only live CPU/GPU I/O.
  - **Single-`MTLCommandBuffer` Iterations & `MTLSharedEvent` CPU Ping-Pong:** Steady-state GPU iterations merge Rollout + GAE + Train into **one `MTLCommandBuffer`** (`sync_ms = 0.01–0.02 ms`), and `--backend cpu` encodes the entire `T`-step half-A / half-B ping-pong rollout + bootstrap into **one `MTLCommandBuffer`** synchronized via `MTLSharedEvent` (crushing per-step driver round-trips to boost CPU C11 `ocean_coop_gather` to **1.37M SPS**!).
  - **Dual Backbone Support (`--arch mingru | mlp`):** Choose fused `[MinGRU + Highway]` for partially observable / memory tasks or `--arch mlp` (with SRAM-pinned Zero-DRAM rollout + Zero-MPS backward) for maximum Markov throughput (**23.46M SPS** @ `H=64`, **9.91M SPS** @ `H=128`).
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
- **Zero Python, PyTorch, MLX, or third-party dependencies.** Compiles cleanly with Apple Clang (`clang++ -O3 -std=c++20 -fobjc-arc -Wall -Wextra -fno-exceptions`) linking only Apple system frameworks (`Metal`, `MetalPerformanceShaders`, `Foundation`, `Accelerate`), with **zero dynamic heap or GPU allocations inside training/rollout/eval hot loops**.

---

## Repository Layout

```text
metalpuffer/
├── Makefile                    # Builds `metalpuffer`, validates 112 shaders, builds `make examples`
├── README.md                   # Architecture, plugin guide, CLI flags, Apple M4 benchmarks
├── shaders/
│   ├── common.h                # Shared structs, ActionSpec/ConvParams/EntityParams/Sgm/FusedRollout, PCG32 RNG
│   ├── puffernet.metal         # SRAM-pinned Zero-DRAM rollout, Zero-MPS SGM fwd/bwd/Split-K dW+db, Entity MHA, Hybrid Conv2D, MinGRU
│   ├── ppo.metal               # Fused GAE, PPO + KL-Anchor + BC loss/grads (Discrete/MD/Cont/ContTanh), AdamW
│   └── envs.metal              # Pure GPU-resident built-ins: squared, snake, breakout + custom telemetry helper
├── envs/
│   ├── puffer_env.h            # PufferLib Ocean-compatible zero-copy C11 Env ABI (+ CTDE, masks, difficulty, metrics)
│   ├── plugin_abi.h            # Drop-in --env-lib (.dylib) ABI v3 (CTDE, difficulty, RGBA render, masks, telemetry)
│   ├── squared.h / snake.h / breakout.h
├── runtime/
│   ├── puffernet.js            # Zero-dependency Browser & Node.js ESM runtime (.json/.mpw v1–v4, EntityAttn, Conv2D, MLP & MinGRU)
│   └── puffernet.h             # Zero-dependency C11 runtime (ARM NEON / AVX2 / 4x4 Batched SGEMM, .mpw v1–v4, EntityAttn)
├── examples/
│   ├── ocean_coop_gather.c     # ABI v3 2-agent Co-op: CTDE(22) + Auto-Curriculum + Masking + RGBA render + rescue_rate
│   ├── gpu_sandbox_coop.metal  # Pure-GPU Multi-Object Shuffled Cargo Rescue (entity_obs=8,8,8 + Curriculum + RGBA render)
│   ├── gpu_quadrotor.metal     # Pure-GPU 2D Planar Quadrotor Hover & Waypoint Racing (continuous_tanh(2) + Wind + RGBA render)
│   ├── gpu_pointmass.metal     # Continuous 2D thruster + drift currents + RGBA render (.metal)
│   ├── gpu_duel_arena.metal    # Pure-GPU 1v1 "Sumo Dash Arena" + Self-Play + Masking + RGBA render (.metal)
│   └── gpu_predator_prey.metal # Pure-GPU 1v1 Asymmetric Predator vs Prey (--num-policies 2) + pillar + RGBA render (.metal)
└── src/
    ├── main.mm                 # CLI parser, --init-env scaffolder, --bc / --eval / --convert / --dist-* dispatch
    ├── arena.hpp               # Static contiguous Shared & Private (GPU-compressed) bump allocators + Blit clear
    ├── metal_ctx.hpp           # MTLDevice, 112 pipelines, ActionSpec, ConvSpec, EntitySpec, CpuPlugin(v3) & GpuMetalPlugin loaders
    ├── dist.hpp                # Zero-dependency POSIX TCP multi-Mac engine (Sync Local-SGD / DiLoCo + exact Chan Welford + Async PBT)
    ├── network.mm              # Zero-MPS FP16 PufferNet (SRAM-pinned rollout, Split-K dW+db, fused dX+SiLU_bwd, v8 ckpt)
    ├── ppo.mm                  # Single-CmdBuf GPU, Distributed Sync/PBT hooks, Adaptive-KL, --save-best, JSONL --log, MTLSharedEvent CPU
    ├── replay_inspector.hpp    # Base64 RGBA encoder, built-in renderers, self-contained HTML5 Replay Inspector emitter
    ├── protein.mm              # Pareto-frontier hyperparameter sweeper (time vs return)
    ├── dashboard.mm            # Live ANSI TUI + POSIX-socket HTTP/SSE Canvas dashboard (live plugin RGBA, cluster SPS, diff, Elo)
    └── tests.mm                # 24-way fp64 gradcheck + SGM fwd/bwd/Split-K + SRAM rollout + Entity invariance + CPU/GPU env parity
```

---

## Drop-in Plugins, Entity Attention, Hard-Task RL & Deployment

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

### 5. Pure-GPU Self-Play (`--self-play`) & Heterogeneous Co-Evolution (`--num-policies K`)
```bash
# Symmetric 1v1 PFSP Self-Play League (9.95M SPS, 16M steps in 1.62s, Elo 1218)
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
# 14.84M SPS on squared (MLP-1 H=64, 16M steps in 1.09s -> 0.925 return!)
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

### 3. Single-CmdBuf GPU Pipelining & `MTLSharedEvent` CPU Ping-Pong (`src/ppo.mm`)
- **`--backend gpu`:** Steady-state iterations encode **Rollout + GAE + PPO Train** into a **single `MTLCommandBuffer`** (overlapped 1-deep with CPU encoding, `sync_ms = 0.02–0.04 ms`). In `--arch mlp` FP16 mode, the entire $T$-step rollout + bootstrap runs inside **one single `MTLComputeCommandEncoder`** with zero MPS encoder switches!
- **`--backend cpu`:** Encodes all $T$ ping-pong half-A / half-B GPU policy slices + bootstrap into **one `MTLCommandBuffer`** synchronized with GCD P-core environment stepping via `MTLSharedEvent` (`waitUntilSignaledValue:timeoutMS:`), eliminating `2*T` per-step kernel-driver round-trips.
- **Zero-Copy Contiguous Minibatch Fast-Path:** When `--minibatches 1` on contiguous observations, aliases rollout tensors directly and uses hardware Blit DMA instead of scattered gather kernels.

---

## Build

```bash
make clean && make          # Core engine + validates all 112 Metal compute pipelines (0 warnings)
make examples               # Builds examples/ocean_coop_gather.dylib (ABI v3)
```

If Xcode's offline Metal compiler (`xcrun metal` / `metallib`) is installed, `make` builds `default.metallib`; on CommandLineTools-only macOS, `make` validates all 112 compute pipelines via Metal's runtime compiler (`./metalpuffer --compile-shaders`) with zero warnings.

---

## Verification & Benchmarks (Apple M4, 16 GB Unified Memory)

**Test Machine:** Apple M4 (4P + 6E CPU cores, 10-core Apple M4 GPU, 16.0 GB LPDDR5X Unified RAM, macOS Darwin 25.5.0 arm64, Apple Clang 21.0.0)

### 1. 24-Way Numerical Gradient Verification + Entity Invariance + SGM Multi-Tile Parity (`./metalpuffer --test-grad`)
Central finite differences (`eps = 1e-4`) computed in CPU `fp64` with mid-sequence `done = 1` resets and active PPO policy/value clipping across every differentiable kernel in the engine:

| Configuration | Precision | Worst Metric | Status |
|---|---|---:|:---:|
| **`sgm_64x64_bias_silu_f16` multi-tile (`137×128×132`)** | FP16→FP32 | `max_pre = 4.303e-04`, `max_out = 3.724e-04` | **PASS** |
| **`sgm_64x64_dx_f16` fused accum+SiLU (`137×128×76`)** | FP16→FP32 | `max_err = 1.489e-04` | **PASS** |
| **`sgm_splitk_dw_db` (`32×32` & `64×64`, `sk=4..8`)** | FP16→FP32 | `max_dW = 9.970e-07`, `max_db = 4.356e-06` | **PASS** |
| **SRAM-Pinned Zero-DRAM Rollout (`H=64` & `H=128`, `L=2`)** | FP16→FP32 | `val ≤ 9.54e-07`, `lp ≤ 1.19e-07`, `0` mismatches | **PASS** |
| **Entity Permutation Invariance & Zero Mask Leak** | FP32 / FP16 | `perm = 2.328e-10 / 0.000e+00`, `leak = 0.000e+00` | **PASS** |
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

### 4. CPU vs GPU Environment Parity & Raw Stepping (`./metalpuffer --test-env`)
1,000-step parity (64 envs, identical seeds & actions):
- `squared`: `obs_diff = 0.00e+00`, `rew_diff = 0.00e+00`, `done_diff = 0.00e+00`, `episodes = 1022/1022` — **PASS** (`2.08B SPS` raw GPU @ 16,384 envs)
- `snake`: `obs_diff = 0.00e+00`, `rew_diff = 0.00e+00`, `done_diff = 0.00e+00`, `episodes = 3149/3149` — **PASS**
- `breakout`: `obs_diff = 0.00e+00`, `rew_diff = 0.00e+00`, `done_diff = 0.00e+00`, `episodes = 1102/1102` — **PASS** (`550M SPS` raw GPU @ 16,384 envs)

### 5. End-to-End RL Convergence, Throughput, Distributed & `--eval` Benchmarks (Apple M4)
All runs use `gamma = 0.99`, `gae_lambda = 0.95`, zero NaNs:

| Benchmark | Arch / Mode / Features | Wall Time | Total SPS | Train Metric | Eval / Notes | NaNs |
|---|---|---:|---:|---|---|---:|
| **`squared` (GPU MLP-1, `H=64`)** | **SRAM-Pinned Rollout + Zero-MPS**, `8192×16, 16M, ep=1` | **0.69 s** | **23,460,159** | **0.925** (`len 7.5`) | `r=0.93ms` (**141M roll SPS**), **`130.8M eval SPS`** (`0.002s`) | 0 |
| **`gpu_duel_arena.metal` (Self-Play)** | **SRAM-Pinned + Self-Play**, `H=128, 4096×32, 8M, ep=1` | **0.57 s** | **14,175,080** | **Elo 1170** (`ko=1.000`) | **+42%** vs unfused SGM+MPS | 0 |
| **`gpu_quadrotor.metal` (`H=64`)** | **SRAM-Pinned + Squashed Tanh + RMS + Symlog**, `8192×16, 12M, ep=2` | **0.90 s** | **13,399,557** | **21.73** (pk `26.08`, **`100.0%` alive**) | `r=0.92ms`, `t=8.82ms`, `2.02` wp/flight | 0 |
| **`squared` (GPU MLP-1, `H=128`)** | **SRAM-Pinned Rollout + Zero-MPS**, `8192×16, 16M, ep=1` | **1.63 s** | **9,911,232** | **0.925** (pk `0.926`, `len 7.5`) | `r=2.61ms`, `t=10.56ms` (**+29%** vs unfused) | 0 |
| **`breakout` (GPU MLP-1, `H=128`)** | **SRAM-Pinned Rollout + Zero-MPS**, `8192×32, ep=1` / `4096×32, ep=2` | **0.87 s / 1.60 s** | **9,292,098 / 5,066,263** | `7.82` @ 8M (`20.18` @ 24M) | **+67%** @ `ep=1`, **+20%** @ `ep=2` | 0 |
| **`gpu_predator_prey.metal` (Co-Evolve ×2)** | **SRAM-Pinned + 2 Policies**, `H=128, 4096×32, 8M, ep=1` | **0.88 s** | **9,228,957** | **2 independent nets** (`catch=0.992`) | **+33%** vs unfused SGM+MPS | 0 |
| **`gpu_quadrotor.metal` (`H=128`)** | **SRAM-Pinned + Squashed Tanh + RMS + Symlog**, `4096×32, ep=2` | **1.46 s** | **5,581,485** | **`100.0%` alive** (`diff→1.00`: `99.4%`, `4.53` wp) | **+37%** vs MPS backward (`4.08M` → `5.58M`) | 0 |
| **`gpu_sandbox_coop.metal` (Entity Attn)** | **Zero-MPS Split-K**, `d=32, H=64` / `d=32, H=128` (`ep=1`) | **2.25 s / 2.92 s** | **3,590,586 / 2,783,808** | **`99.4%–100.0%` clear**, `2.77×` OOD | `d=64 ep=2`: `t=171.9→46.9ms` (**3.67×** train speedup!) | 0 |
| **Multi-Mac Distributed (Loopback Verified)** | `sync` (2R/4R + Chan RMS), `DiLoCo` (`β=0.5`), `pbt` (async 4K vs 2K) | **0.31–0.72 s** | **12.7M–25.6M cluster** | **`r0 == r1 == r2 == r3` bit-identical** | `sync=0.10–0.49ms`, **15 live PBT exploits**, 0 deadlocks | 0 |
| **`squared` (GPU MinGRU, `L=2 H=128`)** | **Zero-MPS FP16**, `8192×16, 4M, ep=1` | **2.08 s** | **1,949,826** | **0.924** (pk `0.925`, `len 7.6`) | Full recurrent MinGRU+Highway, 0 MPS calls | 0 |
| **`ocean_coop_gather.dylib` (CPU MLP-1)** | `MTLSharedEvent + CTDE(18/22) + Curriculum + MD(5,2)+mask, 2048×32, 6M` | **4.41 s** | **1,368,117** | **`diff: 0.00→1.00`**, **`rescue=1.000`** | **5.244** (pk `5.300`), **2.38×** speedup | 0 |
| **`snake` Hybrid Conv2D (`MLP-1` / `MinGRU`)** | `MPS-GEMM Conv2D 3×12×12+16 + symlog, 4096×32, 16M, ep=1` | **29.24 s** | **551,371** | **22.459** (`MinGRU ep=2`: **29.977**, pk **`30.359`**!) | `MinGRU ep=1`: **471K SPS** (`23.84` food/ep) | 0 |

---

## CLI Flag Reference

- **Environments, Plugins & Scaffolding:** `--env <squared|snake|breakout>`, `--env-lib <path.dylib>`, `--env-metal <path.metal>`, `--backend <gpu|cpu>`, `--init-env <name> [--metal|--c11]`
- **Backbone & Precision:** `--arch <mingru|mlp>`, `--fp16` (default), `--fp32`, `--obs-rms`, `--symlog`, `--squash-actions`
- **Encoders & Rollout:** `--obs-shape <C,H,W>`, `--entity-obs <E,K,D>`, `--entity-embed <Dm>`, `--entity-heads <nH>`, `--num-envs <N>`, `--bptt <T>`, `--hidden <H>`, `--layers <L>`, `--epochs <E>`, `--minibatches <M>`, `--total-steps <S>`, `--async`, `--seed <u64>`
- **Multi-Mac Distributed Cluster:** `--dist-master <host:port>`, `--dist-rank <r>`, `--dist-world <W>`, `--dist-mode <sync|pbt>`, `--sync-every <K>`, `--dist-momentum <beta>`
- **Imitation Learning & KL-Anchored PPO:** `--bc <demos.bin>`, `--bc-epochs <E>`, `--kl-ref <ckpt>`, `--kl-coef <float>`, `--record-demos <out.bin>`
- **Automatic Curriculum:** `--curriculum <metric|return>`, `--curr-target <float>`, `--curr-step <float>`, `--difficulty <float>`
- **Self-Play & Multi-Policy Co-Evolution:** `--self-play`, `--sp-pool <N>`, `--sp-every <I>`, `--num-policies <K>`, `--eval-opp <ckpt>`
- **PPO / Optimizer:** `--lr`, `--target-kl <float>`, `--gamma`, `--gae-lambda`, `--clip-coef`, `--vf-coef`, `--ent-coef`, `--max-grad-norm`, `--wd`, `--no-anneal`
- **Checkpoints, Logging, Eval, Replay & Export:** `--save <ckpt>`, `--save-best <ckpt>`, `--log <metrics.jsonl>`, `--load <ckpt>`, `--eval [ckpt]`, `--episodes <N>`, `--deterministic` / `--stochastic`, `--record-eval <out.html|out.json>`, `--export-infer <out.json|out.mpw>`, `--convert <ckpt> <out.json|out.mpw>`
- **Observability & Tuning:** `--sweep <trials>`, `--web <port>` (live Canvas + SSE plugin RGBA streaming), `--no-tui`, `--profile`
