<p align="center">
  <img src="assets/logo.png" width="220" alt="metalpuffer logo" />
</p>

<h1 align="center">metalpuffer</h1>

<p align="center">
  <strong>Native Apple Silicon Metal RL Engine</strong><br/>
  Zero-dependency C11 + Objective-C++ + MSL engine for Apple Silicon UMA, inspired by <a href="https://github.com/PufferAI/PufferLib">PufferLib</a>.
</p>

- **Up to 2.21M End-to-End PPO + MinGRU SPS** (and **1.73M SPS** on runtime-compiled continuous `.metal` plugins) on a base **Apple M4 (10-core GPU, 16 GB RAM)** via FP16 mixed-precision Metal kernels, fused simdgroup rollout heads, and 1-deep CPU/GPU command pipelining.
- **Drop-in Environment Plugins (Zero Engine Edits):**
  - `--env-lib <path.dylib>`: Zero-copy UMA C11 plugin ABI (`envs/plugin_abi.h`) supporting single-agent and multi-agent shared-policy teams (`agents_per_env >= 1`).
  - `--env-metal <path.metal>`: Runtime-compiled pure-GPU Metal environment plugin with automatic FP16/FP32 observation support (`mp_obs_t`).
- **General Action Spaces + Online GPU `obs_rms`:** Supports **Discrete** (≤32), **MultiDiscrete** (≤8 branches, sum ≤32), and **Continuous Diagonal Gaussian** (≤16 dims with learnable `log_std`), plus optional online GPU Welford observation normalization (`--obs-rms`, persisted in checkpoints and inference exports).
- **Train-to-Deploy in One Command:** Sub-second policy evaluator (`--eval`), clean zero-padding inference export (`--export-infer` / `--convert` to `.json` or `.mpw`), and drop-in zero-dependency runtimes in **JavaScript/ESM** ([runtime/puffernet.js](runtime/puffernet.js)) and **single-header C11** ([runtime/puffernet.h](runtime/puffernet.h)) verified to `~1e-6` parity against Metal GPU.
- **Zero Python, PyTorch, MLX, or third-party dependencies.** Compiles strictly with Apple Clang (`clang++ -O3 -std=c++20 -fobjc-arc -Wall -Wextra`) linking only Apple system frameworks (`Metal`, `MetalPerformanceShaders`, `Foundation`, `Accelerate`).
- **Zero dynamic heap or GPU allocations inside the training/rollout/eval hot loops.**

---

## Repository Layout

```text
metalpuffer/
├── Makefile                    # Builds `metalpuffer`, validates shaders, builds `make examples`
├── README.md                   # Architecture, plugin guide, CLI flags, Apple M4 benchmarks
├── shaders/
│   ├── common.h                # Shared structs, ActionSpec constants, bit-exact PCG32 RNG
│   ├── puffernet.metal         # Fused SiLU, MinGRU+Highway fwd/bwd, obs_rms, unified rollout sampler
│   ├── ppo.metal               # Fused GAE, Discrete/MultiDiscrete/Continuous PPO loss, AdamW
│   └── envs.metal              # Pure GPU-resident built-ins: squared, snake, breakout
├── envs/
│   ├── puffer_env.h            # PufferLib Ocean-compatible zero-copy C11 Env ABI
│   ├── plugin_abi.h            # Drop-in --env-lib (.dylib) single/multi-agent plugin ABI
│   ├── squared.h / snake.h / breakout.h
├── runtime/
│   ├── puffernet.js            # Zero-dependency Browser & Node.js ESM inference runtime (.json / .mpw)
│   └── puffernet.h             # Zero-dependency single-header C11 inference runtime (.mpw)
├── examples/
│   ├── ocean_coop_gather.c     # 2-agent cooperative MultiDiscrete [5,2] C11 .dylib plugin
│   └── gpu_pointmass.metal     # Continuous 2D thruster + drift currents GPU .metal plugin
└── src/
    ├── main.mm                 # CLI parser, hardware probe, --eval / --convert / mode dispatch
    ├── arena.hpp               # Static contiguous MTLResourceStorageModeShared bump allocators
    ├── metal_ctx.hpp           # MTLDevice, pipelines, ActionSpec, CpuPlugin & GpuMetalPlugin loaders
    ├── network.mm              # PufferNet fwd/bwd, v4 checkpoints (+ obs_rms), .json/.mpw export
    ├── ppo.mm                  # GPU single-cmdbuf & CPU GCD ping-pong rollout, PPO learner, --eval
    ├── protein.mm              # Pareto-frontier hyperparameter sweeper (time vs return)
    ├── dashboard.mm            # Live ANSI TUI + POSIX-socket HTTP/SSE Canvas dashboard
    └── tests.mm                # 6-way fp64 gradcheck + CPU/GPU env parity + per-stage profiler
```

---

## Drop-in Environment Plugins & Standalone Deployment

### 1. C11 Zero-Copy UMA Plugin (`--env-lib <path.dylib>`)
Include `envs/plugin_abi.h` and export `mp_plugin_spec`, `mp_plugin_init`, and `mp_plugin_step` (see [examples/ocean_coop_gather.c](examples/ocean_coop_gather.c) for a full 2-agent cooperative MultiDiscrete example). When `agents_per_env > 1`, `metalpuffer` automatically aligns ping-pong halves and GCD worker chunks to whole teams so a multi-agent episode is never split across threads or GPU/CPU halves.

```bash
make examples
./metalpuffer --env-lib examples/ocean_coop_gather.dylib \
  --num-envs 1024 --bptt 32 --obs-rms --total-steps 4000000 \
  --save coop.ckpt --export-infer coop.json
./metalpuffer --env-lib examples/ocean_coop_gather.dylib --eval coop.ckpt --episodes 500
```

### 2. Pure-GPU Runtime-Compiled Metal Plugin (`--env-metal <path.metal>`)
Add a single metadata comment at the top of your `.metal` file and define `kernel void mp_env_init` and `kernel void mp_env_step` using `mp_obs_t` + `mp_write_obs(...)` (see [examples/gpu_pointmass.metal](examples/gpu_pointmass.metal)). The same file automatically compiles for both `--fp16` and `--fp32` with `MTLMathModeSafe` + precise math:

```metal
// @mp_env name=pointmass obs_dim=8 action_type=continuous action_dim=2 state_bytes=64
```

```bash
./metalpuffer --env-metal examples/gpu_pointmass.metal \
  --num-envs 4096 --bptt 32 --epochs 1 --obs-rms --ent-coef 0.002 \
  --total-steps 16000000 --save pm.ckpt --export-infer pm.mpw
./metalpuffer --env-metal examples/gpu_pointmass.metal --eval pm.ckpt --episodes 500
```

### 3. Deploy Anywhere (Browser / Node.js / C11)
Export directly during training (`--export-infer model.json` or `model.mpw`) or convert any saved v4 checkpoint offline (`./metalpuffer --convert model.ckpt model.json`):

```js
// Browser or Node.js (zero dependencies)
import { PufferNet } from './runtime/puffernet.js';

const net = PufferNet.fromJSON(await fetch('./coop.json').then(r => r.json()));
// Or binary: const net = PufferNet.fromMPW(await fetch('./coop.mpw').then(r => r.arrayBuffer()));
const pipState = net.createState();
const kitState = net.createState();

const { actions, value } = net.step(obsFloat32, pipState, { done: false, deterministic: true });
```

```c
// Any C11 app (macOS, Linux, Windows, iOS, WASM — only libc + libm)
#include "runtime/puffernet.h"

MPInferNet net;
MPInferState st;
MPInferOut out;
mp_infer_load_mpw("pm.mpw", &net);
mp_infer_state_init(&net, &st, 42ULL);
mp_infer_step(&net, &st, obs, /*done=*/0, /*deterministic=*/1, &out);
```

---

## Architecture

### 1. Static Contiguous UMA Arenas (`src/arena.hpp`)
Eight 256-byte-aligned bump-allocated `MTLResourceStorageModeShared` arenas (`weights_fp32`, `weights_fp16`, `grads_fp32`, `opt_m`, `opt_v`, `obs_rms`, `activations`, `rollout`) are allocated once at startup. **Global L2 gradient norm clipping + AdamW + inline FP16 weight shadow update + zero-grad** executes as a single Metal kernel launch over `total_params` (`0.017 ms` on Apple M4).

### 2. Mixed-Precision FP16 Fused PufferNet (`src/network.mm`, `shaders/puffernet.metal`)
- **Mixed-Precision Design (`--fp16` default, `--fp32` toggle):** Activations and hidden states use `float16` (cutting UMA DRAM traffic in half); master weights, `log_std`, `obs_rms`, AdamW moments, GAE, PPO ratios, and `dW`/`db` accumulations remain in `float32` via `MPSMatrixMultiplication` (`FP16 × FP16 → FP32`) with O(1)-scaled backward gradients (`alpha = 1/N` on `dW` GEMMs, zero dynamic loss scaling, zero NaNs).
- **Stacked Fused `[MinGRU + Highway]` Blocks (`--layers`, default `2`):** Fused projection `W_blk [3*H, H]`, vectorized `half4` rollout step + **unified fused simdgroup Actor+Critic heads + PCG32 sampler** (supporting Discrete, MultiDiscrete, Continuous Gaussian, and `--deterministic` eval), and `half2` BPTT scans with FP32 recurrence math.
- **Online GPU Welford `obs_rms` (`--obs-rms`):** Lock-free per-feature threadgroup Welford update running once per iteration *after* PPO epochs so rollout and minibatch training always observe identical frozen statistics (`approx_kl` stays clean with zero drift).

### 3. 1-Deep CPU/GPU Pipelining & Dual Environment Backends (`src/ppo.mm`)
- **`--backend gpu`:** Entire $T$-step rollout + bootstrap encoded into a **single `MTLCommandBuffer`**, overlapped 1-deep with CPU encoding (`sync_ms = 0.02 ms`).
- **`--backend cpu`:** Zero-copy UMA ping-pong halves (`A` / `B`) overlapping Metal policy inference on one half with Grand Central Dispatch (`dispatch_apply`) C11 environment stepping on the other half.

---

## Build

```bash
make clean && make          # Core engine + validates all 55 Metal compute pipelines
make examples               # Builds examples/ocean_coop_gather.dylib
```

If Xcode's offline Metal compiler (`xcrun metal` / `metallib`) is installed, `make` builds `default.metallib`; on CommandLineTools-only macOS, `make` validates all 55 compute pipelines via Metal's runtime compiler (`./metalpuffer --compile-shaders`) with zero warnings.

---

## Verification & Benchmarks (Apple M4, 16 GB Unified Memory)

**Test Machine:** Apple M4 (4P + 6E CPU cores, 10-core Apple M4 GPU, 16.0 GB LPDDR5X Unified RAM, macOS Darwin 25.5.0 arm64, Apple Clang 21.0.0)

### 1. 6-Way Numerical Gradient Verification (`./metalpuffer --test-grad`)
Central finite differences (`eps = 1e-4`) computed in CPU `fp64` across `T = 16` with mid-sequence `done = 1` resets and active PPO policy/value clipping:

| Action Space | Precision | Forward Loss `|diff|` | Worst Metric | Status |
|---|---|---:|---:|:---:|
| `discrete(4)` | FP32 Full | `2.009e-08` | `max_rel = 3.166e-05` (`< 1e-3`) | **PASS** |
| `discrete(4)` | FP16 Mixed | `1.554e-06` | `rel_l2 = 1.083e-03` (`< 5e-3`) | **PASS** |
| `multidiscrete(5,2,3)` | FP32 Full | `1.457e-08` | `max_rel = 1.349e-05` (`< 1e-3`) | **PASS** |
| `multidiscrete(5,2,3)` | FP16 Mixed | `3.962e-06` | `rel_l2 = 5.188e-04` (`< 5e-3`) | **PASS** |
| `continuous(3)` (+ `log_std`) | FP32 Full | `3.595e-08` | `max_rel = 3.841e-05` (`log_std: 2.44e-06`) | **PASS** |
| `continuous(3)` (+ `log_std`) | FP16 Mixed | `2.495e-05` | `rel_l2 = 5.779e-04` (`log_std: 7.86e-05`) | **PASS** |

### 2. Standalone Runtime Parity (Metal GPU vs `runtime/puffernet.h` C11 vs `runtime/puffernet.js` ESM)
12-step recurrent trajectories with mid-sequence `done = 1` resets across exported `.mpw` and `.json` models:

| Exported Model | GPU vs C11 `val_rel` | GPU vs C11 `head_rel` | C11 vs JS `head_rel` | Action Mismatches | Status |
|---|---:|---:|---:|---:|:---:|
| `squared` (`discrete(4)`) | `4.90e-07` | `8.14e-07` | `8.24e-07` | `0 / 12` | **PASS** |
| `ocean_coop_gather` (`multidiscrete(5,2) + obs_rms`) | `2.35e-07` | `1.01e-06` | `1.30e-06` | `0 / 24` | **PASS** |
| `gpu_pointmass` (`continuous(2) + obs_rms`) | `2.27e-07` | `6.26e-07` | `8.55e-07` | `0 / 24` | **PASS** |

### 3. CPU vs GPU Environment Parity (`./metalpuffer --test-env`)
1,000-step parity (64 envs, identical seeds & actions):
- `squared`: `obs_diff = 0.00e+00`, `rew_diff = 0.00e+00`, `done_diff = 0.00e+00`, `episodes = 1022/1022` — **PASS**
- `snake`: `obs_diff = 0.00e+00`, `rew_diff = 0.00e+00`, `done_diff = 0.00e+00`, `episodes = 3149/3149` — **PASS**
- `breakout`: `obs_diff = 0.00e+00`, `rew_diff = 0.00e+00`, `done_diff = 0.00e+00`, `episodes = 1102/1102` — **PASS**

### 4. End-to-End PPO + MinGRU Convergence, Throughput & `--eval` Benchmarks (Apple M4)
All runs use 2-layer `H = 128` PufferNet, `minibatches = 4`, `lr = 3e-3` (linear anneal), `gamma = 0.99`, `gae_lambda = 0.95`:

| Benchmark | Mode / Config | Wall Time | Total SPS | Final Ep Return | Eval Return (500 eps, det) | NaNs |
|---|---|---:|---:|---:|---:|:---:|
| **`squared` (GPU FP16)** | `4096×32, 8M, epochs=1` | **3.68 s** | **2,205,777** | **0.925** | **0.925 ± 0.015** (`0.007s`) | 0 |
| **`breakout` (GPU FP16)** | `4096×32, 24M, epochs=1` | **11.16 s** | **2,160,422** | **19.062** | — | 0 |
| **`gpu_pointmass.metal` (GPU FP16)** | `continuous(2), 4096×32, 16M, ep=1, obs_rms` | **9.30 s** | **1,733,978** | **54.386** (pk `58.5`) | **61.571 ± 4.538** (`0.074s`) | 0 |
| **`snake` (GPU FP16)** | `4096×32, 16M, epochs=1` | **10.43 s** | **1,545,842** | **29.947** | — | 0 |
| **`squared` (CPU UMA FP16)** | `1024×16, 2M, epochs=1` | **2.88 s** | **698,905** | **0.925** | — | 0 |
| **`ocean_coop_gather.dylib` (CPU FP16)** | `2-agent multidiscrete(5,2), 1024×32, 4M, obs_rms` | **12.67 s** | **318,095** | **5.020** (len `26.2`) | **4.931 ± 0.470** (`0.107s`) | 0 |
| `breakout` (GPU FP16) | `4096×32, 24M, epochs=2` | 19.74 s | 1,221,652 | **20.723** | — | 0 |
| `snake` (GPU FP16) | `4096×32, 16M, epochs=2` | 16.96 s | 950,430 | **35.375** | — | 0 |

---

## Reproducing Results & CLI Reference

```bash
# Build engine + example C11 plugin
make clean && make && make examples

# Verification gates (6-way gradcheck, CPU/GPU env parity, per-stage profiler)
./metalpuffer --test-grad
./metalpuffer --test-env
./metalpuffer --profile

# 2.2M SPS built-in FP16 training + 7ms eval
./metalpuffer --env squared  --backend gpu --num-envs 4096 --bptt 32 --epochs 1 --total-steps 8000000 --save sq.ckpt
./metalpuffer --env squared  --eval sq.ckpt --episodes 500
./metalpuffer --env breakout --backend gpu --num-envs 4096 --bptt 32 --epochs 1 --total-steps 24000000
./metalpuffer --env snake    --backend gpu --num-envs 4096 --bptt 32 --epochs 1 --total-steps 16000000

# Drop-in C11 2-agent cooperative plugin (.dylib) + obs_rms + JS/C export + eval
./metalpuffer --env-lib examples/ocean_coop_gather.dylib --num-envs 1024 --bptt 32 --obs-rms \
  --total-steps 4000000 --save coop.ckpt --export-infer coop.json
./metalpuffer --convert coop.ckpt coop.mpw
./metalpuffer --env-lib examples/ocean_coop_gather.dylib --eval coop.ckpt --episodes 500

# Drop-in pure-GPU continuous control plugin (.metal) + obs_rms + eval
./metalpuffer --env-metal examples/gpu_pointmass.metal --num-envs 4096 --bptt 32 --epochs 1 \
  --obs-rms --ent-coef 0.002 --total-steps 16000000 --save pm.ckpt --export-infer pm.mpw
./metalpuffer --env-metal examples/gpu_pointmass.metal --eval pm.ckpt --episodes 500

# Live HTML5 Canvas + SSE Dashboard (http://127.0.0.1:8080/)
./metalpuffer --env breakout --backend gpu --num-envs 4096 --bptt 32 --epochs 1 --total-steps 24000000 --web 8080

# Protein-lite Pareto hyperparameter sweeper (works with built-ins & plugins)
./metalpuffer --env squared --backend gpu --num-envs 4096 --total-steps 1000000 --sweep 8
```

### All CLI Flags
- **Environments & Plugins:** `--env <squared|snake|breakout>`, `--env-lib <path.dylib>`, `--env-metal <path.metal>`, `--backend <gpu|cpu>`
- **Precision & Normalization:** `--fp16` (default), `--fp32`, `--obs-rms`
- **Model & Rollout:** `--num-envs <N>`, `--bptt <T>`, `--hidden <H>`, `--layers <L>`, `--epochs <E>`, `--minibatches <M>`, `--total-steps <S>`, `--async`, `--seed <u64>`
- **PPO / Optimizer:** `--lr`, `--gamma`, `--gae-lambda`, `--clip-coef`, `--vf-coef`, `--ent-coef`, `--max-grad-norm`, `--wd`, `--no-anneal`
- **Checkpoints, Eval & Export:** `--save <ckpt>`, `--load <ckpt>`, `--eval [ckpt]`, `--episodes <N>`, `--deterministic` / `--stochastic`, `--export-infer <out.json|out.mpw>`, `--convert <ckpt> <out.json|out.mpw>`
- **Observability & Tuning:** `--sweep <trials>`, `--web <port>`, `--no-tui`
