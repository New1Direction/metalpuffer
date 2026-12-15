<p align="center">
  <img src="assets/logo.png" width="220" alt="metalpuffer logo" />
</p>

<h1 align="center">metalpuffer</h1>

<p align="center">
  <strong>Native Apple Silicon Metal RL Engine</strong><br/>
  Zero-dependency C11 + Objective-C++ + MSL engine for Apple Silicon UMA, inspired by <a href="https://github.com/PufferAI/PufferLib">PufferLib</a>.
</p>

- **Up to 2.79M SPS Pure-GPU Self-Play, 2.24M SPS Single-Agent, 2.23M SPS 2-Policy Co-Evolution, and 478K SPS Hybrid MPS-GEMM Conv2D** on a base **Apple M4 (10-core GPU, 16 GB RAM)** via FP16 mixed-precision Metal kernels, fused simdgroup rollout heads, and 1-deep CPU/GPU command pipelining.
- **Hard-Task RL Suite (Built-In, Zero External Libraries):**
  - **Bounded `tanh`-Squashed Continuous Control (`--squash-actions`):** Exact symmetric Jacobian log-prob (`2 * (log 2 - |u| - log(1 + exp(-2*|u|)))`) across Metal rollout, PPO, BC, and JS/C11 runtimes — hitting **2.20M SPS** on continuous GPU physics.
  - **Asymmetric Actor-Critic / CTDE (`critic_obs_dim > 0`):** Decoupled 2-layer SiLU privileged critic MLP with its own online GPU Welford `c_rms` during training; Actor stays strictly local-obs-only so `--export-infer` automatically strips privileged state for deployment.
  - **Demo Recording → Behavior Cloning (`--bc`) → KL-Anchored PPO (`--kl-ref`):** Record trajectories (`--record-demos`), pretrain from scratch on GPU in **< 0.6s**, and fine-tune with analytical reverse-KL anchoring (`--kl-coef`) at **1.78M SPS** without catastrophic forgetting.
  - **Automatic Curriculum (`--curriculum <metric|return>`):** Dynamically ramps `difficulty ∈ [0, 1]` inside both C11 and Metal plugins whenever your tracked metric clears `--curr-target`.
- **Hybrid Hardware-Wall Spatial Conv2D (`--obs-shape C,H,W`):** Combines zero-`im2col` threadgroup-SRAM-tiled `3×3` Conv2D during rollout (`60ms`) with **MPS-GEMM-backed Conv2D (`im2col` + `MPSMatrixMultiplication` + `col2im`)** during training (`216ms`) — boosting Conv2D+Symlog `snake` to **477.6K SPS** (`2.3×` over direct Conv2D).
- **Multi-Agent Self-Play & Heterogeneous Co-Evolution:**
  - **PFSP Self-Play League (`--self-play`):** Static pre-allocated opponent snapshot pool with Prioritized Fictitious Self-Play, anchored Elo (`1000`), and head-to-head `--eval-opp`.
  - **Heterogeneous Multi-Policy Co-Evolution (`--num-policies K`):** Co-train `K = 2..4` completely independent policies (weights, AdamW, `obs_rms`, checkpoints `.ckpt`, `.ckpt.p1`, ...) in contiguous GPU/CPU slices (`2.23M SPS` on 2-policy Predator vs Prey).
- **Live Plugin Visual Debugger & Interactive HTML5 Replay Inspector:**
  - Optional `mp_plugin_render` (C11 ABI v3) and `mp_env_render` (Metal `.metal`) 64×64 RGBA framebuffer hooks stream live frames over SSE directly to `--web <port>`.
  - `--record-eval <out.html|out.json>` emits a self-contained, zero-dependency **HTML5 Canvas Replay Inspector** comparing Best vs Worst completed episodes with play/pause/scrubber, critic `V(s)`, cumulative return, MinGRU `||h||`, actions, and legal masks.
- **Drop-in Environment Plugins (ABI v3 & Runtime-Compiled `.metal`, Zero Engine Edits):**
  - `--env-lib <path.dylib>`: Zero-copy UMA C11 plugin ABI (`envs/plugin_abi.h`) supporting multi-agent teams, action masking, CTDE `critic_obs`, `difficulty`, live RGBA `mp_plugin_render`, spatial obs shapes, and up to 4 custom telemetry metrics.
  - `--env-metal <path.metal>`: Runtime-compiled pure-GPU Metal plugin with automatic FP16/FP32 obs (`mp_obs_t`), CTDE (`mp_write_cobs`), masks (`mp_write_mask`), `mp_env_render`, and custom telemetry (`gpu_record_episode_m`).
- **Train-to-Deploy in One Command:** Sub-second evaluator (`--eval`), clean v2 zero-padding inference export (`--export-infer` / `--convert` to `.json` or `.mpw`), and zero-dependency runtimes in **JavaScript/ESM** ([runtime/puffernet.js](runtime/puffernet.js)) and **single-header C11** ([runtime/puffernet.h](runtime/puffernet.h)) supporting `continuous_tanh`, Conv2D, `obs_rms`, `symlog`, and action masking — verified to `< 9e-6` parity.
- **Zero Python, PyTorch, MLX, or third-party dependencies.** Compiles cleanly with Apple Clang (`clang++ -O3 -std=c++20 -fobjc-arc -Wall -Wextra -fno-exceptions`) linking only Apple system frameworks (`Metal`, `MetalPerformanceShaders`, `Foundation`, `Accelerate`), with **zero dynamic heap or GPU allocations inside training/rollout/eval hot loops**.

---

## Repository Layout

```text
metalpuffer/
├── Makefile                    # Builds `metalpuffer`, validates 92 shaders, builds `make examples`
├── README.md                   # Architecture, plugin guide, CLI flags, Apple M4 benchmarks
├── shaders/
│   ├── common.h                # Shared structs, ActionSpec/ConvParams, MPDemoHeader, bit-exact PCG32 RNG
│   ├── puffernet.metal         # Hybrid MPS-GEMM + SRAM-tiled Conv2D, MinGRU+Highway, obs_rms, squashed/masked sampler
│   ├── ppo.metal               # Fused GAE, PPO + KL-Anchor + BC loss/grads (Discrete/MD/Cont/ContTanh), AdamW
│   └── envs.metal              # Pure GPU-resident built-ins: squared, snake, breakout + custom telemetry helper
├── envs/
│   ├── puffer_env.h            # PufferLib Ocean-compatible zero-copy C11 Env ABI (+ CTDE, masks, difficulty, metrics)
│   ├── plugin_abi.h            # Drop-in --env-lib (.dylib) ABI v3 (CTDE, difficulty, RGBA render, masks, telemetry)
│   ├── squared.h / snake.h / breakout.h
├── runtime/
│   ├── puffernet.js            # Zero-dependency Browser & Node.js ESM runtime (.json/.mpw v1 & v2, tanh, Conv2D, mask, symlog)
│   └── puffernet.h             # Zero-dependency single-header C11 runtime (.mpw v1 & v2, tanh, Conv2D, mask, symlog)
├── examples/
│   ├── ocean_coop_gather.c     # ABI v3 2-agent Co-op: CTDE(22) + Auto-Curriculum + Masking + RGBA render + rescue_rate
│   ├── gpu_pointmass.metal     # Continuous 2D thruster + drift currents + RGBA render (.metal)
│   ├── gpu_duel_arena.metal    # Pure-GPU 1v1 "Sumo Dash Arena" + Self-Play + Masking + RGBA render (.metal)
│   └── gpu_predator_prey.metal # Pure-GPU 1v1 Asymmetric Predator vs Prey (--num-policies 2) + pillar + RGBA render (.metal)
└── src/
    ├── main.mm                 # CLI parser, hardware probe, --bc / --eval / --convert / mode dispatch
    ├── arena.hpp               # Static contiguous MTLResourceStorageModeShared bump allocators
    ├── metal_ctx.hpp           # MTLDevice, 92 pipelines, ActionSpec, ConvSpec, CpuPlugin(v3) & GpuMetalPlugin loaders
    ├── network.mm              # PufferNet (Hybrid Conv2D -> MinGRU+Highway -> Actor + CTDE Critic), v6 ckpt, v2 export
    ├── ppo.mm                  # GPU & CPU rollouts, SelfPlayPool, Multi-Policy Co-Evolution, KL-PPO, BC, --eval/--record-*
    ├── replay_inspector.hpp    # Base64 RGBA encoder, built-in renderers, self-contained HTML5 Replay Inspector emitter
    ├── protein.mm              # Pareto-frontier hyperparameter sweeper (time vs return)
    ├── dashboard.mm            # Live ANSI TUI + POSIX-socket HTTP/SSE Canvas dashboard (live plugin RGBA, diff, Elo)
    └── tests.mm                # 20-way fp64 gradcheck + CPU/GPU env parity + per-stage profiler
```

---

## Drop-in Plugins, Hard-Task RL, Co-Evolution & Deployment

### 1. Asymmetric CTDE + Auto-Curriculum + Live RGBA Render (`--env-lib`, ABI v3)
Include `envs/plugin_abi.h` and export `mp_plugin_spec`, `mp_plugin_init`, `mp_plugin_step`, and optional `mp_plugin_render`. In [examples/ocean_coop_gather.c](examples/ocean_coop_gather.c), the Actor sees 18 local ego-relative features while the CTDE Critic sees 22 privileged global features (true currents, both grips, difficulty), `--curriculum rescue_rate` ramps ocean currents past solo-towing strength, and `mp_plugin_render` streams live 64×64 frames to `--web` and `--record-eval`:

```bash
make examples
./metalpuffer --env-lib examples/ocean_coop_gather.dylib --num-envs 1024 --bptt 32 \
  --obs-rms --symlog --curriculum rescue_rate --curr-target 0.85 --curr-step 0.15 \
  --total-steps 6000000 --save coop_ctde.ckpt --export-infer coop_ctde.json

# Evaluate at max difficulty (1.0) and export an interactive HTML5 Replay Inspector
./metalpuffer --env-lib examples/ocean_coop_gather.dylib --eval coop_ctde.ckpt \
  --difficulty 1.0 --episodes 500 --record-eval coop_replay.html
```

### 2. Squashed Continuous Control → Demo Record → Behavior Cloning → KL-Anchored PPO
Train bounded `tanh`-squashed continuous policies (`--squash-actions`), record trajectories (`--record-demos`), pretrain a fresh policy with GPU Behavior Cloning (`--bc`, `< 0.6s`), and fine-tune with reverse-KL anchoring (`--kl-ref` + `--kl-coef`):

```bash
# 1. Train squashed continuous teacher (2.20M SPS)
./metalpuffer --env-metal examples/gpu_pointmass.metal --squash-actions --obs-rms --symlog \
  --ent-coef 0.001 --num-envs 4096 --bptt 32 --epochs 1 --total-steps 12000000 \
  --save pm_tanh.ckpt --export-infer pm_tanh.json

# 2. Record MPDM demonstrations + HTML5 Replay Inspector
./metalpuffer --env-metal examples/gpu_pointmass.metal --squash-actions --eval pm_tanh.ckpt \
  --episodes 256 --record-demos pm_demos.bin --record-eval pm_replay.html

# 3. Behavior Cloning from scratch on GPU (0.55s -> matches teacher!)
./metalpuffer --bc pm_demos.bin --bc-epochs 30 --bptt 32 --lr 3e-3 --ent-coef 0.0 \
  --obs-rms --symlog --save pm_bc.ckpt

# 4. KL-Anchored PPO fine-tuning (1.78M SPS, anchored to BC reference)
./metalpuffer --env-metal examples/gpu_pointmass.metal --squash-actions --obs-rms --symlog \
  --ent-coef 0.001 --load pm_bc.ckpt --kl-ref pm_bc.ckpt --kl-coef 0.02 \
  --num-envs 4096 --bptt 32 --epochs 1 --lr 1e-3 --total-steps 8000000 --save pm_kl.ckpt
```

### 3. Pure-GPU Self-Play (`--self-play`) & Heterogeneous Co-Evolution (`--num-policies K`)
```bash
# Symmetric 1v1 PFSP Self-Play League (2.79M SPS, Elo 1277)
./metalpuffer --env-metal examples/gpu_duel_arena.metal --self-play \
  --num-envs 4096 --bptt 32 --epochs 1 --obs-rms --symlog --total-steps 16000000 \
  --save duel.ckpt --export-infer duel.mpw

# Asymmetric 1v1 Predator vs Prey Co-Evolution (2.23M SPS, 2 independent policies)
./metalpuffer --env-metal examples/gpu_predator_prey.metal --num-policies 2 \
  --num-envs 4096 --bptt 32 --epochs 1 --obs-rms --symlog --total-steps 16000000 \
  --save tag.ckpt --export-infer tag.json

# Head-to-head eval (Predator = tag.ckpt vs Prey = tag.ckpt.p1) + Replay Inspector
./metalpuffer --env-metal examples/gpu_predator_prey.metal \
  --eval tag.ckpt --eval-opp tag.ckpt.p1 --episodes 500 --record-eval tag_replay.html
```

### 4. Hybrid MPS-GEMM Spatial Conv2D Front-End (`--obs-shape C,H,W`)
```bash
# 478K SPS on Apple M4 (SRAM-tiled rollout + MPS-GEMM training)
./metalpuffer --env snake --backend gpu --obs-shape 3,12,12 --symlog \
  --num-envs 4096 --bptt 32 --epochs 1 --total-steps 16000000 \
  --save snake_mps.ckpt --export-infer snake_mps.json
./metalpuffer --convert snake_mps.ckpt snake_mps.mpw
```

### 5. Deploy Anywhere (Browser / Node.js / C11)
Export directly during training (`--export-infer model.json` or `model.mpw`) or convert any saved v6 checkpoint offline (`./metalpuffer --convert model.ckpt model.mpw`). CTDE models automatically export the actor-only local-obs network:

```js
// Browser or Node.js (zero dependencies)
import { PufferNet } from './runtime/puffernet.js';

const net = PufferNet.fromJSON(await fetch('./coop_ctde.json').then(r => r.json()));
// Or binary v2: const net = PufferNet.fromMPW(await fetch('./pm_tanh.mpw').then(r => r.arrayBuffer()));
const state = net.createState();
const { actions, value } = net.step(obsFloat32, state, {
  done: false,
  deterministic: true,
  mask: legalMaskUint8, // optional: 1=legal, 0=illegal
});
```

```c
// Any C11 app (macOS, Linux, Windows, iOS, WASM — only libc + libm)
#include "runtime/puffernet.h"

MPInferNet net;
MPInferState st;
MPInferOut out;
mp_infer_load_mpw("pm_tanh.mpw", &net);
mp_infer_state_init(&net, &st, 42ULL);
mp_infer_step_masked(&net, &st, obs, legal_mask, /*done=*/0, /*deterministic=*/1, &out);
```

---

## Architecture

### 1. Static Contiguous UMA Arenas (`src/arena.hpp`)
Eight 256-byte-aligned bump-allocated `MTLResourceStorageModeShared` arenas (`weights_fp32`, `weights_fp16`, `grads_fp32`, `opt_m`, `opt_v`, `obs_rms`, `activations`, `rollout`) are allocated once at startup. **Global L2 gradient norm clipping + AdamW + inline FP16 weight shadow update + zero-grad** executes as a single Metal kernel launch over `total_params` (`0.017 ms` on Apple M4).

### 2. Mixed-Precision FP16 Fused PufferNet (`src/network.mm`, `shaders/puffernet.metal`)
- **Mixed-Precision Design (`--fp16` default, `--fp32` toggle):** Activations and hidden states use `float16`; master weights, `log_std`, `obs_rms`, `c_rms`, AdamW moments, GAE, PPO/KL/BC ratios, and `dW`/`db` accumulations remain in `float32` via `MPSMatrixMultiplication` (`FP16 × FP16 → FP32`) with `1/N`-scaled backward gradients (zero dynamic loss scaling, zero NaNs).
- **Hybrid Conv2D:** Rollout runs zero-`im2col` threadgroup-SRAM-tiled `3×3` Conv2D + SiLU (`60 ms` @ `B=4096`), while minibatch training runs `im2col` + `MPSMatrixMultiplication` + `col2im` (`216 ms` @ `N=32768`), halving training latency while keeping rollout memory flat.
- **Stacked Fused `[MinGRU + Highway]` + Asymmetric CTDE Critic:** Fused `W_blk [3*H, H]`, vectorized `half4` rollout step + unified fused simdgroup Actor+Critic heads + PCG32 sampler (`Discrete`, `MultiDiscrete`, `Continuous`, `ContinuousTanh`, action masking, `symexp` decode), and optional decoupled 2-layer SiLU CTDE critic MLP (`W_c_fc1`, `W_c_fc2`, `W_critic`) with independent `c_rms`.

### 3. Zero-Overhead Command Batching & Dual Environment Engine (`src/ppo.mm`)
- **`--backend gpu`:** Entire $T$-step rollout + bootstrap encoded into a **single `MTLCommandBuffer`**, overlapped 1-deep with CPU encoding (`sync_ms = 0.01–0.09 ms`).
- **`--backend cpu`:** Zero-copy UMA ping-pong halves (`A` / `B`) overlapping Metal policy inference on one half with Grand Central Dispatch (`dispatch_apply`) C11 environment stepping on the other half.
- **`--self-play` & `--num-policies K`:** Contiguous agent-slice layout (`[p*B_slice .. (p+1)*B_slice - 1]`) keeps GAE and minibatch gather kernels completely unchanged across PFSP self-play and heterogeneous multi-policy co-evolution.

---

## Build

```bash
make clean && make          # Core engine + validates all 92 Metal compute pipelines (0 warnings)
make examples               # Builds examples/ocean_coop_gather.dylib (ABI v3)
```

If Xcode's offline Metal compiler (`xcrun metal` / `metallib`) is installed, `make` builds `default.metallib`; on CommandLineTools-only macOS, `make` validates all 92 compute pipelines via Metal's runtime compiler (`./metalpuffer --compile-shaders`) with zero warnings.

---

## Verification & Benchmarks (Apple M4, 16 GB Unified Memory)

**Test Machine:** Apple M4 (4P + 6E CPU cores, 10-core Apple M4 GPU, 16.0 GB LPDDR5X Unified RAM, macOS Darwin 25.5.0 arm64, Apple Clang 21.0.0)

### 1. 20-Way Numerical Gradient Verification (`./metalpuffer --test-grad`)
Central finite differences (`eps = 1e-4`) computed in CPU `fp64` with mid-sequence `done = 1` resets and active PPO policy/value clipping across every differentiable kernel in the engine:

| Configuration | Precision | Worst Metric | Status |
|---|---|---:|:---:|
| `discrete(4)` | FP32 / FP16 | `max_rel = 1.240e-05` / `rel_l2 = 7.531e-04` | **PASS** |
| `multidiscrete(5,2,3)` | FP32 / FP16 | `max_rel = 1.674e-05` / `rel_l2 = 7.413e-04` | **PASS** |
| `continuous(3) + log_std` | FP32 / FP16 | `max_rel = 1.430e-05` / `rel_l2 = 6.938e-04` | **PASS** |
| `continuous_tanh(3) + Jacobian` | FP32 / FP16 | `max_rel = 1.808e-05` / `rel_l2 = 6.549e-04` | **PASS** |
| `mask + symlog + MD(5,2)` | FP32 / FP16 | `max_rel = 9.112e-06` / `rel_l2 = 7.149e-04` | **PASS** |
| `conv2d(2x4x4+4) + symlog` (MPS GEMM) | FP32 / FP16 | `max_rel = 3.593e-05` / `rel_l2 = 1.966e-03` | **PASS** |
| `ctde_critic(obs=8, cobs=12) + symlog` | FP32 / FP16 | `max_rel = 1.772e-05` / `rel_l2 = 8.244e-04` | **PASS** |
| `kl_ppo + mask + MD(5,2)` | FP32 / FP16 | `max_rel = 2.345e-05` / `rel_l2 = 1.993e-03` | **PASS** |
| `kl_ppo + continuous_tanh(3)` | FP32 / FP16 | `max_rel = 9.912e-06` / `rel_l2 = 1.088e-03` | **PASS** |
| `bc_loss + mask + MD(5,2)` / `bc_loss + cont_tanh(3)` | FP32 / FP16 | `max_rel = 4.744e-05` / `rel_l2 = 6.517e-04` | **PASS** |

### 2. Standalone v2 Runtime Parity (`runtime/puffernet.h` C11 `-Werror` vs `runtime/puffernet.js` `.json` & `.mpw`)
12-step recurrent trajectories with mid-sequence `done = 1` resets and active action masking (`puffernet.h` compiled with `clang -std=c11 -O3 -Wall -Wextra -Werror`):

| Exported Model | Features Verified | C11 vs JS `head` | C11 vs JS `val` | `.json` vs `.mpw` | Mismatches | Status |
|---|---|---:|---:|---:|:---:|:---:|
| `pm_tanh` | `continuous_tanh(2) + obs_rms + symlog` | `2.16e-06` | `1.87e-05` | `2.38e-07` | `0` | **PASS** |
| `snake_mps` | `conv2d(3x12x12+16) + symlog` | `8.73e-06` | `2.55e-05` | `9.54e-07` | `0` | **PASS** |
| `coop_ctde` | `CTDE actor-only + MD(5,2) + mask + obs_rms + symlog` | `3.84e-06` | `0.00e+00` | `4.77e-07` | `0` | **PASS** |

### 3. CPU vs GPU Environment Parity & Raw Stepping (`./metalpuffer --test-env`)
1,000-step parity (64 envs, identical seeds & actions):
- `squared`: `obs_diff = 0.00e+00`, `rew_diff = 0.00e+00`, `done_diff = 0.00e+00`, `episodes = 1022/1022` — **PASS** (`1.98B SPS` raw GPU @ 16,384 envs)
- `snake`: `obs_diff = 0.00e+00`, `rew_diff = 0.00e+00`, `done_diff = 0.00e+00`, `episodes = 3149/3149` — **PASS**
- `breakout`: `obs_diff = 0.00e+00`, `rew_diff = 0.00e+00`, `done_diff = 0.00e+00`, `episodes = 1102/1102` — **PASS** (`566M SPS` raw GPU @ 16,384 envs)

### 4. End-to-End RL Convergence, Throughput & `--eval` Benchmarks (Apple M4)
All runs use 2-layer `H = 128` PufferNet, `minibatches = 4`, `gamma = 0.99`, `gae_lambda = 0.95`:

| Benchmark | Mode / Features | Wall Time | Total SPS | Train Metric | Eval (500 eps, det) | NaNs |
|---|---|---:|---:|---|---|---:|
| **`gpu_duel_arena.metal` (Self-Play)** | `1v1 discrete(5)+mask, 4096×32, 16M, ep=1, obs_rms+symlog` | **5.78 s** | **2,791,399** | **Elo 1277** (`ko=1.000`) | **98.4% win** vs rnd (`0.009s`), **49.1%** mirror | 0 |
| **`squared` (GPU FP16)** | `8192×16, 8M, ep=1` | **3.62 s** | **2,242,634** | **0.923** (pk `0.926`, `len 7.7`) | **0.925 ± 0.015** | 0 |
| **`gpu_predator_prey.metal` (Co-Evolve ×2)** | `--num-policies 2, discrete(5)+mask, 4096×32, 16M, ep=1` | **7.24 s** | **2,226,697** | **2 independent nets** (`len 49.1`) | **39.0** vs co-evolved prey (**23.1** vs rnd, `3.68M SPS`) | 0 |
| **`gpu_pointmass.metal` (Squashed Tanh)** | `--squash-actions, continuous_tanh(2), 4096×32, 12M, ep=1` | **5.48 s** | **2,199,619** | **54.363** (pk `56.996`) | **50.502 ± 16.622** (max `70.9`) | 0 |
| **`breakout` (GPU FP16)** | `4096×32, 24M, ep=1` | **11.16 s** | **2,160,422** | **19.062** | — | 0 |
| **`gpu_pointmass.metal` (BC → KL-PPO)** | `--bc` (30 ep) → `--kl-ref --kl-coef 0.02` (8M, ep=1) | **0.55s + 4.57s** | **1,779,043** | **BC `mse=0.0067`** → **KL pk `56.590`** | **BC `50.437`** (max `75.6`) → **KL `46.534`** (`4.02M SPS`) | 0 |
| **`snake` MLP (GPU FP16)** | `4096×32, 16M, ep=1` | **10.43 s** | **1,545,842** | **29.947** | — | 0 |
| **`squared` (CPU UMA FP16)** | `1024×16, 2M, ep=1` | **2.88 s** | **698,905** | **0.925** | — | 0 |
| **`ocean_coop_gather.dylib` (ABI v3)** | `CTDE(18/22)+Curriculum+MD(5,2)+mask+symlog, 1024×32, 6M` | **10.50 s** | **574,291** | **`diff: 0.00→1.00`**, `rescue=1.000` | **`diff=1.0`: 5.163**, **500/500 rescues** (`922K SPS`) | 0 |
| **`snake` Hybrid Conv2D (GPU FP16)** | `MPS-GEMM train + SRAM-tiled rollout, 3×12×12+16, 16M` | **33.76 s** | **477,570** | **23.400** (pk `23.990`, `len 244.3`) | **2.3× faster** than direct Conv2D | 0 |

---

## CLI Flag Reference

- **Environments & Plugins:** `--env <squared|snake|breakout>`, `--env-lib <path.dylib>`, `--env-metal <path.metal>`, `--backend <gpu|cpu>`
- **Precision, Normalization, Critic & Action Spaces:** `--fp16` (default), `--fp32`, `--obs-rms`, `--symlog`, `--squash-actions`
- **Architecture & Rollout:** `--obs-shape <C,H,W>`, `--num-envs <N>`, `--bptt <T>`, `--hidden <H>`, `--layers <L>`, `--epochs <E>`, `--minibatches <M>`, `--total-steps <S>`, `--async`, `--seed <u64>`
- **Imitation Learning & KL-Anchored PPO:** `--bc <demos.bin>`, `--bc-epochs <E>`, `--kl-ref <ckpt>`, `--kl-coef <float>`, `--record-demos <out.bin>`
- **Automatic Curriculum:** `--curriculum <metric|return>`, `--curr-target <float>`, `--curr-step <float>`, `--difficulty <float>`
- **Self-Play & Multi-Policy Co-Evolution:** `--self-play`, `--sp-pool <N>`, `--sp-every <I>`, `--num-policies <K>`, `--eval-opp <ckpt>`
- **PPO / Optimizer:** `--lr`, `--gamma`, `--gae-lambda`, `--clip-coef`, `--vf-coef`, `--ent-coef`, `--max-grad-norm`, `--wd`, `--no-anneal`
- **Checkpoints, Eval, Replay & Export:** `--save <ckpt>`, `--load <ckpt>`, `--eval [ckpt]`, `--episodes <N>`, `--deterministic` / `--stochastic`, `--record-eval <out.html|out.json>`, `--export-infer <out.json|out.mpw>`, `--convert <ckpt> <out.json|out.mpw>`
- **Observability & Tuning:** `--sweep <trials>`, `--web <port>` (live Canvas + SSE plugin RGBA streaming), `--no-tui`
