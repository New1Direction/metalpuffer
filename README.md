<p align="center">
  <img src="assets/logo.png" width="220" alt="metalpuffer logo" />
</p>

<h1 align="center">metalpuffer</h1>

<p align="center">
  <strong>Native Apple Silicon Metal RL Engine</strong><br/>
  Zero-dependency C11 + Objective-C++ + MSL engine for Apple Silicon UMA, inspired by <a href="https://github.com/PufferAI/PufferLib">PufferLib</a>.
</p>

- **Up to 14.84M SPS Pure-GPU Single-Agent (`7.69M` @ `H=128`), 9.95M SPS Self-Play League, 6.94M SPS 2-Policy Co-Evolution, 4.23M SPS Breakout (`20.2` return), 4.12M SPS Continuous Physics (`58.7` return), and 1.37M SPS CPU C11 Plugin (`MTLSharedEvent` Ping-Pong + CTDE)** on a base **Apple M4 (10-core GPU, 16 GB RAM)**!
- **Hardware-Wall Metal Architecture:**
  - **Fused 64×64 8-Simdgroup Hardware Matrix Kernel (`sgm_64x64_bias_silu_f16`):** Custom 9.2 KB SRAM `simdgroup_half8x8 → simdgroup_float8x8` GEMM + Bias + SiLU (**1.91× faster** than MPS + elementwise SiLU; **`0.026 ms`** rollout at `B=8192`). Powers Encoder, all `--arch mlp` blocks (enabling a **single `MTLComputeCommandEncoder` for the entire `T`-step GPU rollout**!), and CTDE Critic MLP layers.
  - **GPU-Private Lossless-Compressed Arenas (`MTLResourceStorageModePrivate`):** Weights FP16 shadow, grads, AdamW moments, activations, and GPU rollout tensors live in `StorageModePrivate` (eliminating CPU cache-coherency snooping and unlocking lossless GPU memory compression), while zero-copy `Shared` arenas carry only live CPU/GPU I/O.
  - **Single-`MTLCommandBuffer` Iterations & `MTLSharedEvent` CPU Ping-Pong:** Steady-state GPU iterations merge Rollout + GAE + Train into **one `MTLCommandBuffer`** (`sync_ms = 0.02–0.04 ms`), and `--backend cpu` encodes the entire `T`-step half-A / half-B ping-pong rollout + bootstrap into **one `MTLCommandBuffer`** synchronized via `MTLSharedEvent` (crushing per-step driver round-trips to boost CPU C11 `ocean_coop_gather` to **1.37M SPS**!).
  - **Dual Backbone Support (`--arch mingru | mlp`):** Choose fused `[MinGRU + Highway]` for partially observable / memory tasks or `--arch mlp` (with fused `sgm_64x64_bias_silu_f16`) for maximum Markov throughput (`14.84M SPS` @ `H=64`, `7.69M SPS` @ `H=128`).
- **Hard-Task RL Suite (Built-In, Zero External Libraries):**
  - **Bounded `tanh`-Squashed Continuous Control (`--squash-actions`):** Exact symmetric Jacobian log-prob across Metal rollout, PPO, BC, and JS/C11 runtimes — hitting **4.12M SPS** (`58.66` return) on continuous GPU physics.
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
  - `--env-metal <path.metal>`: Runtime-compiled pure-GPU Metal plugin with automatic FP16/FP32 obs (`mp_obs_t`), CTDE (`mp_write_cobs`), masks (`mp_write_mask`), `mp_env_render`, and custom telemetry (`gpu_record_episode_m`).
- **SIMD-Accelerated Train-to-Deploy in One Command:** Sub-second evaluator (`--eval`, up to **12.61M eval SPS**), v3 inference export (`--export-infer` / `--convert` to `.json` or `.mpw`), and zero-dependency runtimes in **JavaScript/ESM** ([runtime/puffernet.js](runtime/puffernet.js)) and **ARM NEON + AVX2 single-header C11** ([runtime/puffernet.h](runtime/puffernet.h)) with 1–2 ULP vectorized `exp/sigmoid/tanh` and 4×4 register-blocked batched `mp_infer_step_batch` — reaching **1.63M steps/s on a single Apple M4 CPU core (`39.8×` faster than scalar C11!)**.
- **Zero Python, PyTorch, MLX, or third-party dependencies.** Compiles cleanly with Apple Clang (`clang++ -O3 -std=c++20 -fobjc-arc -Wall -Wextra -fno-exceptions`) linking only Apple system frameworks (`Metal`, `MetalPerformanceShaders`, `Foundation`, `Accelerate`), with **zero dynamic heap or GPU allocations inside training/rollout/eval hot loops**.

---

## Repository Layout

```text
metalpuffer/
├── Makefile                    # Builds `metalpuffer`, validates 94 shaders, builds `make examples`
├── README.md                   # Architecture, plugin guide, CLI flags, Apple M4 benchmarks
├── shaders/
│   ├── common.h                # Shared structs, ActionSpec/ConvParams/SgmGemmParams, MPDemoHeader, PCG32 RNG
│   ├── puffernet.metal         # Fused sgm_64x64_bias_silu_f16, Hybrid Conv2D, MinGRU+Highway, obs_rms, sampler
│   ├── ppo.metal               # Fused GAE, PPO + KL-Anchor + BC loss/grads (Discrete/MD/Cont/ContTanh), AdamW
│   └── envs.metal              # Pure GPU-resident built-ins: squared, snake, breakout + custom telemetry helper
├── envs/
│   ├── puffer_env.h            # PufferLib Ocean-compatible zero-copy C11 Env ABI (+ CTDE, masks, difficulty, metrics)
│   ├── plugin_abi.h            # Drop-in --env-lib (.dylib) ABI v3 (CTDE, difficulty, RGBA render, masks, telemetry)
│   ├── squared.h / snake.h / breakout.h
├── runtime/
│   ├── puffernet.js            # Zero-dependency Browser & Node.js ESM runtime (.json/.mpw v1–v3, MLP & MinGRU)
│   └── puffernet.h             # Zero-dependency C11 runtime (ARM NEON / AVX2 / 4x4 Batched SGEMM, .mpw v1–v3)
├── examples/
│   ├── ocean_coop_gather.c     # ABI v3 2-agent Co-op: CTDE(22) + Auto-Curriculum + Masking + RGBA render + rescue_rate
│   ├── gpu_pointmass.metal     # Continuous 2D thruster + drift currents + RGBA render (.metal)
│   ├── gpu_duel_arena.metal    # Pure-GPU 1v1 "Sumo Dash Arena" + Self-Play + Masking + RGBA render (.metal)
│   └── gpu_predator_prey.metal # Pure-GPU 1v1 Asymmetric Predator vs Prey (--num-policies 2) + pillar + RGBA render (.metal)
└── src/
    ├── main.mm                 # CLI parser (--arch mingru|mlp), hardware probe, --bc / --eval / --convert / dispatch
    ├── arena.hpp               # Static contiguous Shared & Private (GPU-compressed) bump allocators + Blit clear
    ├── metal_ctx.hpp           # MTLDevice, 94 pipelines, ActionSpec, ConvSpec, CpuPlugin(v3) & GpuMetalPlugin loaders
    ├── network.mm              # PufferNet (Hybrid Conv2D -> SGM MLP or MinGRU+Highway -> Actor + SGM CTDE Critic), v7 ckpt
    ├── ppo.mm                  # Single-CmdBuf GPU, Single-Encoder MLP rollout, MTLSharedEvent CPU ping-pong, Self-Play, BC, Eval
    ├── replay_inspector.hpp    # Base64 RGBA encoder, built-in renderers, self-contained HTML5 Replay Inspector emitter
    ├── protein.mm              # Pareto-frontier hyperparameter sweeper (time vs return)
    ├── dashboard.mm            # Live ANSI TUI + POSIX-socket HTTP/SSE Canvas dashboard (live plugin RGBA, diff, Elo)
    └── tests.mm                # 22-way fp64 gradcheck + SGM multi-tile parity + CPU/GPU env parity + M4 stage profiler
```

---

## Drop-in Plugins, Hard-Task RL, Co-Evolution & Deployment

### 1. Asymmetric CTDE + Auto-Curriculum + Single-CmdBuf `MTLSharedEvent` Ping-Pong (`--env-lib`, ABI v3)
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

### 2. Squashed Continuous Control → Demo Record → Behavior Cloning → KL-Anchored PPO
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

### 3. Pure-GPU Self-Play (`--self-play`) & Heterogeneous Co-Evolution (`--num-policies K`)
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

### 4. Ultra-High-SPS Built-In GPU Training & Hybrid Conv2D (`--obs-shape C,H,W`)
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

### 5. Deploy Anywhere (Browser / Node.js / ARM NEON & AVX2 C11)
Export directly during training (`--export-infer model.json` or `model.mpw`) or convert any saved v7 checkpoint offline (`./metalpuffer --convert model.ckpt model.mpw`). CTDE models automatically export the actor-only local-obs network:

```js
// Browser or Node.js (zero dependencies, supports both MinGRU & MLP v1–v3)
import { PufferNet } from './runtime/puffernet.js';

const net = PufferNet.fromJSON(await fetch('./coop_ctde.json').then(r => r.json()));
// Or binary v3: const net = PufferNet.fromMPW(await fetch('./coop_ctde.mpw').then(r => r.arrayBuffer()));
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
mp_infer_load_mpw("coop_ctde.mpw", &net);
mp_infer_state_init(&net, &st, 42ULL);

// Single-agent (1.61 us/step MLP-1 | 5.16 us/step MinGRU on Apple M4)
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

### 2. Hybrid Hardware-Matrix PufferNet (`src/network.mm`, `shaders/puffernet.metal`)
- **Fused `sgm_64x64_bias_silu_f16`:** Custom 8-simdgroup 64×64 FP16→FP32 hardware matrix kernel using only 9.2 KB threadgroup SRAM (3 TGs/core occupancy) with fused bias + SiLU epilogue (`0.225–0.500 ms` @ `N=32768`, `0.026 ms` @ `B=8192`). Drives Encoder, all `--arch mlp` blocks, and CTDE Critic MLP layers.
- **Mixed-Precision Design (`--fp16` default, `--fp32` toggle):** Activations and hidden states use `float16`; master weights, `log_std`, `obs_rms`/`c_rms`, AdamW moments, GAE, PPO/KL/BC ratios, and `dW`/`db` accumulations remain in `float32` (`MPSMatrixMultiplication` `FP16 × FP16 → FP32`).
- **Dual Backbone (`--arch mingru | mlp`) + Hybrid Conv2D + CTDE:** Choose fused `[MinGRU + Highway]` (`W_blk [3*H, H]`) for recurrent memory or `--arch mlp` (`W_blk [H, H]`) for maximum Markov throughput, with optional SRAM-tiled/MPS-GEMM Conv2D and decoupled CTDE Critic.

### 3. Single-CmdBuf GPU Pipelining & `MTLSharedEvent` CPU Ping-Pong (`src/ppo.mm`)
- **`--backend gpu`:** Steady-state iterations encode **Rollout + GAE + PPO Train** into a **single `MTLCommandBuffer`** (overlapped 1-deep with CPU encoding, `sync_ms = 0.02–0.04 ms`). In `--arch mlp` FP16 mode, the entire $T$-step rollout + bootstrap runs inside **one single `MTLComputeCommandEncoder`** with zero MPS encoder switches!
- **`--backend cpu`:** Encodes all $T$ ping-pong half-A / half-B GPU policy slices + bootstrap into **one `MTLCommandBuffer`** synchronized with GCD P-core environment stepping via `MTLSharedEvent` (`waitUntilSignaledValue:timeoutMS:`), eliminating `2*T` per-step kernel-driver round-trips.
- **Zero-Copy Contiguous Minibatch Fast-Path:** When `--minibatches 1` on contiguous observations, aliases rollout tensors directly and uses hardware Blit DMA instead of scattered gather kernels.

---

## Build

```bash
make clean && make          # Core engine + validates all 94 Metal compute pipelines (0 warnings)
make examples               # Builds examples/ocean_coop_gather.dylib (ABI v3)
```

If Xcode's offline Metal compiler (`xcrun metal` / `metallib`) is installed, `make` builds `default.metallib`; on CommandLineTools-only macOS, `make` validates all 94 compute pipelines via Metal's runtime compiler (`./metalpuffer --compile-shaders`) with zero warnings.

---

## Verification & Benchmarks (Apple M4, 16 GB Unified Memory)

**Test Machine:** Apple M4 (4P + 6E CPU cores, 10-core Apple M4 GPU, 16.0 GB LPDDR5X Unified RAM, macOS Darwin 25.5.0 arm64, Apple Clang 21.0.0)

### 1. 22-Way Numerical Gradient Verification + SGM Multi-Tile Parity (`./metalpuffer --test-grad`)
Central finite differences (`eps = 1e-4`) computed in CPU `fp64` with mid-sequence `done = 1` resets and active PPO policy/value clipping across every differentiable kernel in the engine:

| Configuration | Precision | Worst Metric | Status |
|---|---|---:|:---:|
| **`sgm_64x64_bias_silu_f16` multi-tile (`137×128×132`)** | FP16→FP32 | `max_pre = 4.303e-04`, `max_out = 3.724e-04` | **PASS** |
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

### 2. Standalone C11 NEON Runtime Speedup & 3-Way Parity (`runtime/puffernet.h` `-Werror` vs `runtime/puffernet.js`)
Compiled strictly with `clang -std=c11 -O3 -Wall -Wextra -Werror`. Vectorized degree-6 NEON `exp4` / `sigmoid4` / `tanh4` matches IEEE-754 `libm` to **1–2 ULPs** (`exp4 rel = 2.53e-07`, `sigmoid4/tanh4 abs = 1.19e-07`):

| Model (`H=128`) | Mode | Single-Core Latency | Single-Core Throughput | Speedup vs Scalar | Single vs Batch Parity | Mismatches |
|---|---|---:|---:|---:|---:|:---:|
| `MinGRU (L=2)` | Scalar C11 (baseline) | `24.26 µs/step` | `41,220 steps/s` | `1.0×` | — | — |
| `MinGRU (L=2)` | **NEON Single-Agent** | **`5.16 µs/step`** | **`193,753 steps/s`** | **`4.7×`** | `4.77e-07` | `0` |
| `MinGRU (L=2)` | **NEON Batched (`B=64`)** | **`2.49 µs/agent`** | **`401,518 steps/s`** | **`9.7×`** | `4.77e-07` | `0` |
| `MLP (L=1)` | **NEON Single-Agent** | **`1.61 µs/step`** | **`621,601 steps/s`** | **`15.1×`** | `1.43e-06` | `0` |
| `MLP (L=1)` | **NEON Batched (`B=64`)** | **`0.61 µs/agent`** | **`1,629,494 steps/s`** | **`39.8×`** | `1.43e-06` | `0` |

Cross-runtime JS (`.json` vs `.mpw` v3) parity: `1.19e-07` (`MinGRU`) / `4.77e-07` (`MLP`), **0 action mismatches** across C11 NEON, JS `.mpw`, and JS `.json`.

### 3. CPU vs GPU Environment Parity & Raw Stepping (`./metalpuffer --test-env`)
1,000-step parity (64 envs, identical seeds & actions):
- `squared`: `obs_diff = 0.00e+00`, `rew_diff = 0.00e+00`, `done_diff = 0.00e+00`, `episodes = 1022/1022` — **PASS** (`1.20B SPS` raw GPU @ 16,384 envs)
- `snake`: `obs_diff = 0.00e+00`, `rew_diff = 0.00e+00`, `done_diff = 0.00e+00`, `episodes = 3149/3149` — **PASS**
- `breakout`: `obs_diff = 0.00e+00`, `rew_diff = 0.00e+00`, `done_diff = 0.00e+00`, `episodes = 1102/1102` — **PASS** (`590M SPS` raw GPU @ 16,384 envs)

### 4. End-to-End RL Convergence, Throughput & `--eval` Benchmarks (Apple M4)
All runs use `gamma = 0.99`, `gae_lambda = 0.95`, `minibatches = 4`, zero NaNs:

| Benchmark | Arch / Mode / Features | Wall Time | Total SPS | Train Metric | Eval / Notes | NaNs |
|---|---|---:|---:|---|---|---:|
| **`squared` (GPU MLP-1, `H=64`)** | `--arch mlp --layers 1 --hidden 64, 8192×16, 16M, ep=1` | **1.09 s** | **14,837,326** | **0.925** (`len 7.5`) | `r=2.82ms`, `t=6.34ms`, `s=0.04ms` | 0 |
| **`gpu_duel_arena.metal` (Self-Play)** | `--arch mlp --layers 1 --self-play, 4096×32, 16M, ep=1` | **1.62 s** | **9,947,318** | **Elo 1218** (`ko=1.000`, `pool=9`) | **3.57×** vs MinGRU self-play | 0 |
| **`squared` (GPU MLP-1, `H=128`)** | `--arch mlp --layers 1, 8192×16, 16M, ep=1` | **2.10 s** | **7,685,357** | **0.925** (pk `0.927`, `len 7.5`) | **0.926 ± 0.015** (**12.61M eval SPS**, `0.005s`!) | 0 |
| **`gpu_predator_prey.metal` (Co-Evolve ×2)** | `--arch mlp --layers 1 --num-policies 2, 4096×32, 16M, ep=1` | **2.32 s** | **6,938,406** | **2 independent nets** (`catch=0.984`) | **3.11×** vs MinGRU co-evolution | 0 |
| **`breakout` (GPU MLP-1, `H=128`)** | `--arch mlp --layers 1, 4096×32, 24M, ep=2` | **5.70 s** | **4,233,546** | **20.184** (pk `20.217`, `len 974.8`) | **5.55M SPS** @ `8192×32 ep=1` | 0 |
| **`gpu_pointmass.metal` (Squashed Tanh)** | `--arch mlp --layers 1 --squash-actions --obs-rms --symlog, 16M, ep=2` | **3.92 s** | **4,115,510** | **58.657** (pk `58.657`) | Exact tanh-Jacobian continuous | 0 |
| **`squared` (GPU MinGRU, `L=2 H=128`)** | `8192×16, 8M, ep=1, Private + SGM Enc` | **3.61 s** | **2,252,777** | **0.924** (pk `0.925`, `len 7.6`) | **0.919 ± 0.018** (`4.61M eval SPS`) | 0 |
| **`ocean_coop_gather.dylib` (CPU MLP-1)** | `MTLSharedEvent + CTDE(18/22) + Curriculum + MD(5,2)+mask, 2048×32, 6M` | **4.41 s** | **1,368,117** | **`diff: 0.00→1.00`**, **`rescue=1.000`** | **5.244** (pk `5.300`), **2.38×** speedup | 0 |
| **`ocean_coop_gather.dylib` (CPU MinGRU)** | `MTLSharedEvent + CTDE(18/22) + Curriculum + MD(5,2)+mask, 2048×32, 6M` | **8.11 s** | **743,422** | **`diff: 0.00→1.00`**, **`rescue=1.000`** | **5.244** (pk `5.298`), **+30%** vs multi-cmdbuf | 0 |
| **`snake` Hybrid Conv2D (`MLP-1` / `MinGRU`)** | `MPS-GEMM Conv2D 3×12×12+16 + symlog, 4096×32, 16M, ep=1` | **29.24 s** | **551,371** | **22.459** (`MinGRU ep=2`: **29.977**, pk **`30.359`**!) | `MinGRU ep=1`: **471K SPS** (`23.84` food/ep) | 0 |

---

## CLI Flag Reference

- **Environments & Plugins:** `--env <squared|snake|breakout>`, `--env-lib <path.dylib>`, `--env-metal <path.metal>`, `--backend <gpu|cpu>`
- **Backbone & Precision:** `--arch <mingru|mlp>`, `--fp16` (default), `--fp32`, `--obs-rms`, `--symlog`, `--squash-actions`
- **Architecture & Rollout:** `--obs-shape <C,H,W>`, `--num-envs <N>`, `--bptt <T>`, `--hidden <H>`, `--layers <L>`, `--epochs <E>`, `--minibatches <M>`, `--total-steps <S>`, `--async`, `--seed <u64>`
- **Imitation Learning & KL-Anchored PPO:** `--bc <demos.bin>`, `--bc-epochs <E>`, `--kl-ref <ckpt>`, `--kl-coef <float>`, `--record-demos <out.bin>`
- **Automatic Curriculum:** `--curriculum <metric|return>`, `--curr-target <float>`, `--curr-step <float>`, `--difficulty <float>`
- **Self-Play & Multi-Policy Co-Evolution:** `--self-play`, `--sp-pool <N>`, `--sp-every <I>`, `--num-policies <K>`, `--eval-opp <ckpt>`
- **PPO / Optimizer:** `--lr`, `--gamma`, `--gae-lambda`, `--clip-coef`, `--vf-coef`, `--ent-coef`, `--max-grad-norm`, `--wd`, `--no-anneal`
- **Checkpoints, Eval, Replay & Export:** `--save <ckpt>`, `--load <ckpt>`, `--eval [ckpt]`, `--episodes <N>`, `--deterministic` / `--stochastic`, `--record-eval <out.html|out.json>`, `--export-infer <out.json|out.mpw>`, `--convert <ckpt> <out.json|out.mpw>`
- **Observability & Tuning:** `--sweep <trials>`, `--web <port>` (live Canvas + SSE plugin RGBA streaming), `--no-tui`, `--profile`
