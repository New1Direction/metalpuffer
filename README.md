<p align="center">
  <img src="assets/logo.png" width="220" alt="metalpuffer logo" />
</p>

<h1 align="center">metalpuffer</h1>

<p align="center">
  <strong>Native Apple Silicon Metal RL Engine</strong><br/>
  Zero-dependency C11 + Objective-C++ + MSL engine for Apple Silicon UMA, inspired by <a href="https://github.com/PufferAI/PufferLib">PufferLib</a>.
</p>

- **Up to 2.79M SPS Pure-GPU Self-Play & 2.21M SPS Single-Agent PPO + MinGRU** on a base **Apple M4 (10-core GPU, 16 GB RAM)** via FP16 mixed-precision Metal kernels, fused simdgroup rollout heads, and 1-deep CPU/GPU command pipelining.
- **Drop-in Environment Plugins (ABI v2, Zero Engine Edits):**
  - `--env-lib <path.dylib>`: Zero-copy UMA C11 plugin ABI (`envs/plugin_abi.h`) supporting single-agent & multi-agent shared-policy teams (`agents_per_env >= 1`), **action masking**, **spatial obs shapes**, and **up to 4 custom live telemetry metrics**.
  - `--env-metal <path.metal>`: Runtime-compiled pure-GPU Metal environment plugin with automatic FP16/FP32 observation support (`mp_obs_t`), inline action masks (`mp_write_mask`), and custom telemetry (`gpu_record_episode_m`).
- **General Action Spaces + Action Masking + Spatial Conv2D + Symlog Critic:**
  - Supports **Discrete** (≤32), **MultiDiscrete** (≤8 branches, sum ≤32), and **Continuous Diagonal Gaussian** (≤16 dims with learnable `log_std`).
  - **Action Masking:** Zero-overhead `uint8_t` legal-action masks (`1=legal, 0=illegal`) across rollout sampling, masked PPO entropy/log-prob/exact-zero-illegal-grad, and standalone JS/C11 inference.
  - **Spatial Conv2D Front-End (`--obs-shape C,H,W`):** 2-layer threadgroup-tiled strided `3×3` Conv2D + SiLU (zero `im2col`, zero atomics) with automatic hybrid `[C*H*W spatial | trailing flat scalars]` concatenation into PufferNet.
  - **Online GPU `obs_rms` (`--obs-rms`) + DreamerV3 Symlog Critic (`--symlog`):** Scale-invariant value learning in symlog space with `symexp` decoding for GAE and inference.
- **Native Self-Play / PFSP Frozen Opponent League (`--self-play`):** Static pre-allocated opponent snapshot pool with Prioritized Fictitious Self-Play (PFSP), pinned Elo 1000 anchor, live Elo rating, contiguous split-half GPU/CPU 2-player stepping, and head-to-head `--eval-opp` evaluation.
- **Train-to-Deploy in One Command:** Sub-second policy evaluator (`--eval`), clean v2 zero-padding inference export (`--export-infer` / `--convert` to `.json` or `.mpw`), and zero-dependency runtimes in **JavaScript/ESM** ([runtime/puffernet.js](runtime/puffernet.js)) and **single-header C11** ([runtime/puffernet.h](runtime/puffernet.h)) supporting Conv2D, `obs_rms`, `symlog`, and action masking—verified to `≤ 2.11e-6` parity against Metal GPU.
- **Zero Python, PyTorch, MLX, or third-party dependencies.** Compiles strictly with Apple Clang (`clang++ -O3 -std=c++20 -fobjc-arc -Wall -Wextra`) linking only Apple system frameworks (`Metal`, `MetalPerformanceShaders`, `Foundation`, `Accelerate`).
- **Zero dynamic heap or GPU allocations inside the training/rollout/eval hot loops.**

---

## Repository Layout

```text
metalpuffer/
├── Makefile                    # Builds `metalpuffer`, validates 78 shaders, builds `make examples`
├── README.md                   # Architecture, plugin guide, CLI flags, Apple M4 benchmarks
├── shaders/
│   ├── common.h                # Shared structs, ActionSpec/ConvParams, custom stats, bit-exact PCG32 RNG
│   ├── puffernet.metal         # Tiled Conv2D+SiLU, MinGRU+Highway fwd/bwd, obs_rms, masked/symlog sampler
│   ├── ppo.metal               # Fused GAE, masked/symlog Discrete/MultiDiscrete/Continuous PPO loss, AdamW
│   └── envs.metal              # Pure GPU-resident built-ins: squared, snake, breakout + custom telemetry helper
├── envs/
│   ├── puffer_env.h            # PufferLib Ocean-compatible zero-copy C11 Env ABI (+ masks & custom metrics)
│   ├── plugin_abi.h            # Drop-in --env-lib (.dylib) ABI v2 (multi-agent, masks, Conv2D, telemetry)
│   ├── squared.h / snake.h / breakout.h
├── runtime/
│   ├── puffernet.js            # Zero-dependency Browser & Node.js ESM runtime (.json/.mpw v1 & v2, Conv2D, mask, symlog)
│   └── puffernet.h             # Zero-dependency single-header C11 runtime (.mpw v1 & v2, Conv2D, mask, symlog)
├── examples/
│   ├── ocean_coop_gather.c     # 2-agent cooperative MultiDiscrete [5,2] + action masking + rescue_rate/coop_grip
│   ├── gpu_pointmass.metal     # Continuous 2D thruster + drift currents GPU .metal plugin
│   └── gpu_duel_arena.metal    # Pure-GPU 1v1 competitive "Sumo Dash Arena" + cooldown mask + win_rate/ko_rate
└── src/
    ├── main.mm                 # CLI parser, hardware probe, --eval / --eval-opp / --convert / mode dispatch
    ├── arena.hpp               # Static contiguous MTLResourceStorageModeShared bump allocators
    ├── metal_ctx.hpp           # MTLDevice, 78 pipelines, ActionSpec, ConvSpec, CpuPlugin & GpuMetalPlugin loaders
    ├── network.mm              # PufferNet (Conv2D -> Encoder -> MinGRU+Highway -> Heads), v5 ckpt, v2 export
    ├── ppo.mm                  # GPU single-cmdbuf & CPU GCD ping-pong rollout, SelfPlayPool (PFSP+Elo), PPO, --eval
    ├── protein.mm              # Pareto-frontier hyperparameter sweeper (time vs return)
    ├── dashboard.mm            # Live ANSI TUI + POSIX-socket HTTP/SSE Canvas dashboard (+ custom metrics & Elo)
    └── tests.mm                # 10-way fp64 gradcheck + CPU/GPU env parity + per-stage profiler
```

---

## Drop-in Environment Plugins, Self-Play & Standalone Deployment

### 1. C11 Zero-Copy UMA Plugin (`--env-lib <path.dylib>`, ABI v2)
Include `envs/plugin_abi.h` and export `mp_plugin_spec`, `mp_plugin_init`, and `mp_plugin_step`. Set `has_action_mask = 1`, `obs_c/h/w`, and up to 4 `metric_names` recorded via `puffer_record_episode_m(...)` (see [examples/ocean_coop_gather.c](examples/ocean_coop_gather.c) for a 2-agent cooperative MultiDiscrete example where `GRIP` is masked illegal out of cargo reach and `rescue_rate`/`coop_grip` stream live).

```bash
make examples
./metalpuffer --env-lib examples/ocean_coop_gather.dylib \
  --num-envs 1024 --bptt 32 --obs-rms --symlog --total-steps 4000000 \
  --save coop2.ckpt --export-infer coop2.json
./metalpuffer --env-lib examples/ocean_coop_gather.dylib --eval coop2.ckpt --episodes 500
```

### 2. Pure-GPU Runtime-Compiled Metal Plugin (`--env-metal <path.metal>`)
Add a single metadata comment at the top of your `.metal` file and define `kernel void mp_env_init` and `kernel void mp_env_step` using `mp_obs_t`, `mp_write_obs(...)`, optional `mp_write_mask(...)`, and `gpu_record_episode_m(...)`:

```metal
// Continuous control (examples/gpu_pointmass.metal)
// @mp_env name=pointmass obs_dim=8 action_type=continuous action_dim=2 state_bytes=64

// 1v1 Competitive Self-Play + Action Masking + Custom Metrics (examples/gpu_duel_arena.metal)
// @mp_env name=duel_arena obs_dim=14 action_type=discrete action_dim=5 agents_per_env=2 state_bytes=32 action_mask=1 metrics=win_rate,ko_rate
```

```bash
# Pure-GPU 1v1 Self-Play League (2.79M SPS on Apple M4)
./metalpuffer --env-metal examples/gpu_duel_arena.metal --self-play \
  --num-envs 4096 --bptt 32 --epochs 1 --obs-rms --symlog --total-steps 16000000 \
  --save duel.ckpt --export-infer duel.mpw

# Evaluate vs untrained baseline (98.4% win rate) and mirror match vs itself (~50%)
./metalpuffer --env-metal examples/gpu_duel_arena.metal --self-play --eval duel.ckpt --episodes 500
./metalpuffer --env-metal examples/gpu_duel_arena.metal --eval duel.ckpt --eval-opp duel.ckpt --episodes 500
```

### 3. Spatial Conv2D Front-End (`--obs-shape C,H,W`)
Interpret the leading `C*H*W` elements of any observation vector as a 2D spatial grid processed by two threadgroup-tiled strided `3×3` Conv2D + SiLU layers, concatenating any trailing flat scalar features (`obs_dim - C*H*W`) straight into the linear encoder + MinGRU + Highway trunk:

```bash
./metalpuffer --env snake --backend gpu --obs-shape 3,12,12 --symlog \
  --num-envs 4096 --bptt 32 --epochs 1 --total-steps 16000000 \
  --save snake_conv.ckpt --export-infer snake_conv.json
./metalpuffer --env snake --eval snake_conv.ckpt --episodes 500
```

### 4. Deploy Anywhere (Browser / Node.js / C11)
Export directly during training (`--export-infer model.json` or `model.mpw`) or convert any saved v5 checkpoint offline (`./metalpuffer --convert model.ckpt model.mpw`). Both runtimes natively execute **Conv2D + hybrid flat**, **`obs_rms`**, **`symlog`/`symexp`**, and **action masking**:

```js
// Browser or Node.js (zero dependencies)
import { PufferNet } from './runtime/puffernet.js';

const net = PufferNet.fromJSON(await fetch('./coop2.json').then(r => r.json()));
// Or binary v2: const net = PufferNet.fromMPW(await fetch('./snake_conv.mpw').then(r => r.arrayBuffer()));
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
mp_infer_load_mpw("duel.mpw", &net);
mp_infer_state_init(&net, &st, 42ULL);
mp_infer_step_masked(&net, &st, obs, legal_mask, /*done=*/0, /*deterministic=*/1, &out);
```

---

## Architecture

### 1. Static Contiguous UMA Arenas (`src/arena.hpp`)
Eight 256-byte-aligned bump-allocated `MTLResourceStorageModeShared` arenas (`weights_fp32`, `weights_fp16`, `grads_fp32`, `opt_m`, `opt_v`, `obs_rms`, `activations`, `rollout`) are allocated once at startup. **Global L2 gradient norm clipping + AdamW + inline FP16 weight shadow update + zero-grad** executes as a single Metal kernel launch over `total_params` (`0.017 ms` on Apple M4).

### 2. Mixed-Precision FP16 Fused PufferNet (`src/network.mm`, `shaders/puffernet.metal`)
- **Mixed-Precision Design (`--fp16` default, `--fp32` toggle):** Activations and hidden states use `float16` (cutting UMA DRAM traffic in half); master weights, `log_std`, `obs_rms`, AdamW moments, GAE, PPO ratios, and `dW`/`db` accumulations remain in `float32` via `MPSMatrixMultiplication` (`FP16 × FP16 → FP32`) and FP32 split-N Conv2D reductions with O(1)-scaled backward gradients (`1/N`, zero dynamic loss scaling, zero NaNs).
- **Threadgroup-Tiled Spatial Conv2D:** Zero-`im2col`, zero-atomic `3×3` Conv2D + SiLU forward/backward kernels load 1-pixel zero-padded inputs into on-chip threadgroup SRAM for 100% coalesced DRAM reads, branchless inner FMAs, and fused split-`N` `dW`/`db` partial reductions (with automatic fallback for large image shapes).
- **Stacked Fused `[MinGRU + Highway]` Blocks (`--layers`, default `2`):** Fused projection `W_blk [3*H, H]`, vectorized `half4` rollout step + **unified fused simdgroup Actor+Critic heads + PCG32 sampler** (Discrete, MultiDiscrete, Continuous Gaussian, action masking, `symexp` critic decode, and `--deterministic` eval), and `half2` BPTT scans with FP32 recurrence math.
- **Online GPU Welford `obs_rms` (`--obs-rms`):** Lock-free per-feature threadgroup Welford update running once per iteration *after* PPO epochs so rollout and minibatch training always observe identical frozen statistics.

### 3. Self-Play PFSP League & Dual Environment Backends (`src/ppo.mm`)
- **`--backend gpu`:** Entire $T$-step rollout + bootstrap encoded into a **single `MTLCommandBuffer`**, overlapped 1-deep with CPU encoding (`sync_ms = 0.02–0.09 ms`).
- **`--backend cpu`:** Zero-copy UMA ping-pong halves (`A` / `B`) overlapping Metal policy inference on one half with Grand Central Dispatch (`dispatch_apply`) C11 environment stepping on the other half.
- **`--self-play`:** Contiguous split-half layout (`Seat 0 = [0..M-1]` live learner `net`, `Seat 1 = [M..2M-1]` frozen opponent `opp_net`) keeps GAE and minibatch gather kernels unchanged while updating PFSP win-rate priorities and Elo (anchored at Slot #0 = 1000) synchronously every iteration with zero dynamic allocations.

---

## Build

```bash
make clean && make          # Core engine + validates all 78 Metal compute pipelines
make examples               # Builds examples/ocean_coop_gather.dylib
```

If Xcode's offline Metal compiler (`xcrun metal` / `metallib`) is installed, `make` builds `default.metallib`; on CommandLineTools-only macOS, `make` validates all 78 compute pipelines via Metal's runtime compiler (`./metalpuffer --compile-shaders`) with zero warnings.

---

## Verification & Benchmarks (Apple M4, 16 GB Unified Memory)

**Test Machine:** Apple M4 (4P + 6E CPU cores, 10-core Apple M4 GPU, 16.0 GB LPDDR5X Unified RAM, macOS Darwin 25.5.0 arm64, Apple Clang 21.0.0)

### 1. 10-Way Numerical Gradient Verification (`./metalpuffer --test-grad`)
Central finite differences (`eps = 1e-4`) computed in CPU `fp64` across `T = 16` (or `T = 8` for Conv2D) with mid-sequence `done = 1` resets and active PPO policy/value clipping:

| Configuration | Precision | Forward Loss `\|diff\|` | Worst Metric | Status |
|---|---|---:|---:|:---:|
| `discrete(4)` | FP32 Full | `7.777e-09` | `max_rel = 1.797e-05` (`< 1e-3`) | **PASS** |
| `discrete(4)` | FP16 Mixed | `3.039e-06` | `rel_l2 = 1.171e-03` (`< 5e-3`) | **PASS** |
| `multidiscrete(5,2,3)` | FP32 Full | `4.378e-08` | `max_rel = 1.173e-05` (`< 1e-3`) | **PASS** |
| `multidiscrete(5,2,3)` | FP16 Mixed | `8.753e-06` | `rel_l2 = 5.565e-04` (`< 5e-3`) | **PASS** |
| `continuous(3)` (+ `log_std`) | FP32 Full | `1.047e-08` | `max_rel = 2.482e-05` (`log_std: 5.59e-06`) | **PASS** |
| `continuous(3)` (+ `log_std`) | FP16 Mixed | `1.197e-06` | `rel_l2 = 6.844e-04` (`log_std: 1.44e-04`) | **PASS** |
| `mask + symlog + MD(5,2)` | FP32 Full | `2.111e-07` | `max_rel = 9.187e-06` (`< 1e-3`) | **PASS** |
| `mask + symlog + MD(5,2)` | FP16 Mixed | `1.178e-05` | `rel_l2 = 8.037e-04` (`< 5e-3`) | **PASS** |
| `conv2d(2x4x4+4) + symlog` | FP32 Full | `2.522e-07` | `max_rel = 4.217e-05` (`W_c1/W_c2/d_obs`) | **PASS** |
| `conv2d(2x4x4+4) + symlog` | FP16 Mixed | `1.121e-05` | `rel_l2 = 1.264e-03` (`< 5e-3`) | **PASS** |

### 2. Standalone v2 Runtime Parity (Metal GPU vs `runtime/puffernet.h` C11 vs `runtime/puffernet.js` ESM)
12-step recurrent trajectories with mid-sequence `done = 1` resets and active action masking across exported v2 `.mpw` and `.json` models (`puffernet.h` compiled with `clang -O3 -std=c11 -Wall -Wextra -Werror`):

| Exported Model | GPU vs C11 `val_rel` | GPU vs C11 `head_rel` | C11 vs JS `head_rel` | Mismatches / Illegal | Status |
|---|---:|---:|---:|:---:|:---:|
| `snake_conv` (`conv2d(3x12x12+16) + symlog`) | `8.34e-07` | `7.15e-07` | `8.50e-07` | `0 / 0` | **PASS** |
| `coop2` (`multidiscrete(5,2) + obs_rms + symlog + mask`) | `5.44e-07` | `5.37e-07` | `5.49e-07` | `0 / 0` | **PASS** |
| `duel` (`discrete(5) + obs_rms + symlog + mask`) | `1.95e-06` | `1.49e-06` | `1.44e-06` | `0 / 0` | **PASS** |
| `gpu_pointmass` (`continuous(2) + obs_rms`) | `2.27e-07` | `6.26e-07` | `8.55e-07` | `0 / 0` | **PASS** |

### 3. CPU vs GPU Environment Parity & Raw Stepping (`./metalpuffer --test-env`)
1,000-step parity (64 envs, identical seeds & actions):
- `squared`: `obs_diff = 0.00e+00`, `rew_diff = 0.00e+00`, `done_diff = 0.00e+00`, `episodes = 1022/1022` — **PASS** (`1.13B SPS` raw GPU @ 16,384 envs)
- `snake`: `obs_diff = 0.00e+00`, `rew_diff = 0.00e+00`, `done_diff = 0.00e+00`, `episodes = 3149/3149` — **PASS**
- `breakout`: `obs_diff = 0.00e+00`, `rew_diff = 0.00e+00`, `done_diff = 0.00e+00`, `episodes = 1102/1102` — **PASS** (`520M SPS` raw GPU @ 16,384 envs)

### 4. End-to-End PPO + MinGRU Convergence, Throughput & `--eval` Benchmarks (Apple M4)
All runs use 2-layer `H = 128` PufferNet, `minibatches = 4`, `lr = 3e-3` (linear anneal), `gamma = 0.99`, `gae_lambda = 0.95`:

| Benchmark | Mode / Config | Wall Time | Total SPS | Final Train Metric | Eval (500 eps, det) | NaNs |
|---|---|---:|---:|---|---|---:|
| **`gpu_duel_arena.metal` (Self-Play)** | `1v1 discrete(5)+mask, 4096×32, 16M, ep=1, obs_rms+symlog` | **5.78 s** | **2,791,399** | **Elo 1277** (9 snaps, `ko=1.000`) | **98.4% win** vs rnd (`0.009s`), **49.1%** mirror | 0 |
| **`squared` (GPU FP16)** | `4096×32, 8M, epochs=1` | **3.68–3.92 s** | **2,074,100–2,205,777** | **0.926** (`len 7.4`) | **0.925 ± 0.015** (`0.007s`) | 0 |
| **`breakout` (GPU FP16)** | `4096×32, 24M, epochs=1` | **11.16 s** | **2,160,422** | **19.062** | — | 0 |
| **`gpu_pointmass.metal` (GPU FP16)** | `continuous(2), 4096×32, 16M, ep=1, obs_rms` | **9.30 s** | **1,733,978** | **54.386** (pk `58.5`) | **61.571 ± 4.538** (`0.074s`) | 0 |
| **`snake` MLP (GPU FP16)** | `4096×32, 16M, epochs=1` | **10.43 s** | **1,545,842** | **29.947** | — | 0 |
| **`squared` (CPU UMA FP16)** | `1024×16, 2M, epochs=1` | **2.88 s** | **698,905** | **0.925** | — | 0 |
| **`ocean_coop_gather.dylib` (ABI v2)** | `2-agent MD(5,2)+mask, 1024×32, 4M, obs_rms+symlog` | **7.31 s** | **551,158** | **5.047** (`rescue=1.000`, `coop=0.622`) | **4.929** (`rescue=1.000`, `0.061s`, `1.05M SPS`) | 0 |
| **`snake` Conv2D+Symlog (GPU FP16)** | `conv2d(3x12x12+16), 4096×32, 16M, ep=1, symlog` | **59.72 s** | **269,942** | **23.225** (pk `23.564`) | **21.482 ± 6.882** (`max 38.0`, `0.134s`, `1.44M SPS`) | 0 |

---

## Reproducing Results & CLI Reference

```bash
# Build engine + example C11 plugin
make clean && make && make examples

# Verification gates (10-way gradcheck, CPU/GPU env parity, per-stage profiler)
./metalpuffer --test-grad
./metalpuffer --test-env
./metalpuffer --profile

# 2.79M SPS Pure-GPU 1v1 Self-Play League + Action Masking + Head-to-Head Eval
./metalpuffer --env-metal examples/gpu_duel_arena.metal --self-play \
  --num-envs 4096 --bptt 32 --epochs 1 --obs-rms --symlog --total-steps 16000000 \
  --save duel.ckpt --export-infer duel.json
./metalpuffer --env-metal examples/gpu_duel_arena.metal --self-play --eval duel.ckpt --episodes 500
./metalpuffer --env-metal examples/gpu_duel_arena.metal --eval duel.ckpt --eval-opp duel.ckpt --episodes 500

# Spatial Conv2D + Symlog Critic on Snake + sub-second eval
./metalpuffer --env snake --backend gpu --obs-shape 3,12,12 --symlog \
  --num-envs 4096 --bptt 32 --epochs 1 --total-steps 16000000 \
  --save snake_conv.ckpt --export-infer snake_conv.json
./metalpuffer --convert snake_conv.ckpt snake_conv.mpw
./metalpuffer --env snake --eval snake_conv.ckpt --episodes 500

# Drop-in C11 ABI v2 2-agent cooperative plugin + action masking + custom metrics + symlog
./metalpuffer --env-lib examples/ocean_coop_gather.dylib --num-envs 1024 --bptt 32 \
  --obs-rms --symlog --total-steps 4000000 --save coop2.ckpt --export-infer coop2.json
./metalpuffer --env-lib examples/ocean_coop_gather.dylib --eval coop2.ckpt --episodes 500

# Drop-in pure-GPU continuous control plugin (.metal) + obs_rms + eval
./metalpuffer --env-metal examples/gpu_pointmass.metal --num-envs 4096 --bptt 32 --epochs 1 \
  --obs-rms --ent-coef 0.002 --total-steps 16000000 --save pm.ckpt --export-infer pm.mpw
./metalpuffer --env-metal examples/gpu_pointmass.metal --eval pm.ckpt --episodes 500

# 2.1M+ SPS built-in FP16 training + live HTML5 Canvas SSE Dashboard (http://127.0.0.1:8080/)
./metalpuffer --env squared  --backend gpu --num-envs 4096 --bptt 32 --epochs 1 --total-steps 8000000 --save sq.ckpt
./metalpuffer --env breakout --backend gpu --num-envs 4096 --bptt 32 --epochs 1 --total-steps 24000000 --web 8080

# Protein-lite Pareto hyperparameter sweeper (works with built-ins & plugins)
./metalpuffer --env squared --backend gpu --num-envs 4096 --total-steps 1000000 --sweep 8
```

### All CLI Flags
- **Environments & Plugins:** `--env <squared|snake|breakout>`, `--env-lib <path.dylib>`, `--env-metal <path.metal>`, `--backend <gpu|cpu>`
- **Precision, Normalization & Critic:** `--fp16` (default), `--fp32`, `--obs-rms`, `--symlog`
- **Architecture & Rollout:** `--obs-shape <C,H,W>`, `--num-envs <N>`, `--bptt <T>`, `--hidden <H>`, `--layers <L>`, `--epochs <E>`, `--minibatches <M>`, `--total-steps <S>`, `--async`, `--seed <u64>`
- **Self-Play League:** `--self-play`, `--sp-pool <K>` (default `12`), `--sp-every <I>` (default `15`), `--eval-opp <ckpt>`
- **PPO / Optimizer:** `--lr`, `--gamma`, `--gae-lambda`, `--clip-coef`, `--vf-coef`, `--ent-coef`, `--max-grad-norm`, `--wd`, `--no-anneal`
- **Checkpoints, Eval & Export:** `--save <ckpt>`, `--load <ckpt>`, `--eval [ckpt]`, `--episodes <N>`, `--deterministic` / `--stochastic`, `--export-infer <out.json|out.mpw>`, `--convert <ckpt> <out.json|out.mpw>`
- **Observability & Tuning:** `--sweep <trials>`, `--web <port>`, `--no-tui`
