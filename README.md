# `metalpuffer` — Native Apple Silicon Metal RL Engine

A zero-dependency, high-throughput reinforcement learning engine written in **C11 + Objective-C++ + Metal Shading Language (`.metal`)**, built for Apple Silicon Unified Memory Architecture (UMA) and inspired by [PufferLib](https://github.com/PufferAI/PufferLib).

- **Zero Python, PyTorch, MLX, or third-party dependencies.** Compiles strictly with Apple Clang (`clang++ -O3 -std=c++20 -fobjc-arc -Wall -Wextra`) linking only Apple system frameworks (`Metal`, `MetalPerformanceShaders`, `Foundation`, `Accelerate`).
- **Zero dynamic heap or GPU allocations inside the training/rollout hot loop.** Every parameter, gradient, optimizer state, activation, rollout buffer, and `MPSMatrix` / `MPSMatrixMultiplication` descriptor is statically allocated at startup.
- **100% verified:** Central finite-difference `fp64` gradcheck (`3.17e-5` worst max relative error), bit-exact `0.00e+00` CPU/GPU environment parity over 1,000 steps, and full end-to-end PPO + MinGRU convergence across `squared`, `snake`, and `breakout`.

---

## Architecture

### 1. Static Contiguous UMA Arenas (`src/arena.hpp`)
Six 256-byte-aligned bump-allocated `MTLResourceStorageModeShared` arenas (`weights`, `grads`, `opt_m`, `opt_v`, `activations`, `rollout`) are built via a two-phase startup:
1. Register all tensors and compute aligned offsets.
2. Perform **one** `[device newBufferWithLength:total options:MTLResourceStorageModeShared]` per arena and bind all tensor offsets + direct host pointers.

Because `weights`, `grads`, `opt_m`, and `opt_v` are flat contiguous buffers with identical layout, **global L2 gradient norm clipping + AdamW + zero-grad** executes as a single kernel launch over `total_params` with zero per-layer looping (`0.024 ms` per update on Apple M4).

### 2. Fused PufferNet (`src/network.mm`, `shaders/puffernet.metal`)
- **Encoder:** `Linear(obs_dim, H)` via `MPSMatrixMultiplication` + 2D-dispatched `bias_silu_fwd` (no redundant pre-activation writeback).
- **Stacked Fused `[MinGRU + Highway]` Blocks (`--layers`, default `2`):**
  - Fused projection `W_blk [3*H, H]` computes `[z_logit, h_tilde_raw, gate_pre]` in a **single** `MPSMatrixMultiplication` per layer.
  - **Rollout (`T = 1`):** Single fused kernel `mingru_highway_step_fwd` updates persistent hidden state `[B, H]` with inline `done[b] == 1` reset and applies the Highway carry residual (`y = g * h + (1 - g) * x`).
  - **Training (`T = bptt`):** Fused `mingru_highway_scan_fwd` and `mingru_highway_scan_bwd` keep intermediate `dfx` in registers, handle arbitrary mid-sequence `done == 1` resets cleanly, and accumulate temporal bias gradients (`db_z, db_h, db_g`) in registers before a coalesced 2-stage reduction (`0.016 ms`).
- **Actor & Critic Heads:** Separate orthogonally initialized heads (`gain = 0.01` actor, `gain = 1.0` critic) with fused bias + softmax + PCG32 categorical sampling during rollout.
- **Dual Precision Metal Shader Build (`src/metal_ctx.hpp`):** Neural/PPO kernels use hardware fast transcendentals (`MTLMathModeFast`), while GPU environment physics uses strict IEEE precision (`MTLMathModeSafe` + `MTLMathFloatingPointFunctionsPrecise`) for `0.00e+00` CPU/GPU parity.

### 3. Zero-Overhead Command Batching & Dual Environment Backends (`src/ppo.mm`)
- **`--backend gpu`:** Encodes the **entire $T$-step rollout** (policy forward → PCG32 categorical sample → GPU env step) plus bootstrap value into a **single `MTLCommandBuffer`** with zero `waitUntilCompleted` calls inside the $t$ loop.
- **`--backend cpu`:** PufferLib Ocean-compatible zero-copy C11 ABI (`envs/puffer_env.h`) pointing directly into `MTLBuffer.contents`. Splits environments into ping-pong halves `A` and `B`: while Metal executes policy forward + sampling on half `A`, Grand Central Dispatch (`dispatch_apply`) steps half `B` across Performance cores with **zero `memcpy`**.
- **`--async`:** CleanBa-style 1-epoch double-buffered overlap (`slots[0]` / `slots[1]`).

### 4. Built-in Environments (`envs/*.h`, `shaders/envs.metal`)
| Env | Obs Dim | Actions | Semantics |
|---|---|---|---|
| `squared` | `16` | `4` (U/D/L/R) | 11×11 grid, spawn `(5,5)`, perimeter target; `+1.0` goal, `-0.01`/step, max 64 steps |
| `snake` | `448` | `4` (U/D/L/R) | 12×12 3-ch grid (head/body/food) + dir one-hot + head-relative features; `+1.0` food, `-1.0` crash |
| `breakout` | `37` | `3` (L/Stay/R) | Continuous `[0,1]²` playfield, 4×8 bricks, 2-substep physics; `+1.0`/brick, `+5.0` clear, `-1.0` miss |

---

## Build

```bash
make clean && make
```

If Xcode's offline Metal compiler (`xcrun metal` / `metallib`) is installed, `make` builds `default.metallib`; on CommandLineTools-only macOS, `make` validates all 28 compute pipelines via Metal's runtime compiler (`./metalpuffer --compile-shaders`) with zero warnings.

---

## Benchmarks (Measured on Apple M4, 16 GB Unified Memory)

**Test Machine:** Apple M4 (4P + 6E CPU cores, 10-core Apple M4 GPU, 16.0 GB LPDDR5X Unified RAM, macOS Darwin 25.5.0 arm64, Apple Clang 21.0.0)

### 1. Numerical Gradient Verification (`./metalpuffer --test-grad`)
Central finite differences (`eps = 1e-4`) computed in CPU `double` (`fp64`) against Metal `fp32` backward across `T = 16` with mid-sequence `done = 1` resets and active PPO policy/value clipping:

- **Forward Loss Parity:** CPU `fp64` = `-0.07192236` | GPU `fp32` = `-0.07192238` | `|diff| = 2.009e-08`
- **Worst Max Relative Error across all 12 checked tensors:** **`3.166e-05`** (pass threshold `< 1.000e-03`)

| Tensor | Elements | Max Abs Err | Max Rel Err | Status |
|---|---:|---:|---:|:---:|
| `W_enc` | 128 | `1.785e-09` | `4.654e-06` | PASS |
| `b_enc` | 16 | `1.356e-09` | `3.728e-06` | PASS |
| `L0.W_blk (MG+HW)` | 768 | `1.054e-09` | `3.127e-06` | PASS |
| `L0.b_blk (MG+HW)` | 48 | `2.184e-09` | `8.685e-06` | PASS |
| `L1.W_blk (MG+HW)` | 768 | `1.440e-09` | `8.016e-06` | PASS |
| `L1.b_blk (MG+HW)` | 48 | `4.095e-09` | `3.166e-05` | PASS |
| `W_actor` | 64 | `3.078e-09` | `2.489e-06` | PASS |
| `b_actor` | 4 | `1.355e-08` | `7.182e-07` | PASS |
| `W_critic` | 16 | `2.376e-09` | `6.619e-07` | PASS |
| `b_critic` | 1 | `1.463e-09` | `8.174e-08` | PASS |
| `d_h0 (T=16)` | 128 | `3.675e-10` | `1.179e-06` | PASS |
| `d_obs` | 512 | `7.402e-10` | `2.558e-06` | PASS |

### 2. CPU vs GPU Environment Parity & Raw Sim Throughput (`./metalpuffer --test-env`)
**1,000-step Parity (64 envs, identical seeds & actions):**
- `squared`: `obs_diff = 0.00e+00`, `rew_diff = 0.00e+00`, `done_diff = 0.00e+00`, `episodes = 1022/1022` — **PASS**
- `snake`: `obs_diff = 0.00e+00`, `rew_diff = 0.00e+00`, `done_diff = 0.00e+00`, `episodes = 3149/3149` — **PASS**
- `breakout`: `obs_diff = 0.00e+00`, `rew_diff = 0.00e+00`, `done_diff = 0.00e+00`, `episodes = 1102/1102` — **PASS**

**Raw Environment Stepping Throughput (CPU GCD vs GPU Metal):**

| Env | `num_envs` | CPU GCD (M SPS) | GPU Metal (M SPS) | GPU / CPU |
|---|---:|---:|---:|---:|
| `squared` | 4,096 | 169.44 M | 846.88 M | 5.00× |
| `squared` | 16,384 | 224.06 M | **1,995.70 M** | **8.91×** |
| `squared` | 65,536 | 321.12 M | 1,167.00 M | 3.63× |
| `snake` | 4,096 | 40.56 M | 37.74 M | 0.93× |
| `snake` | 16,384 | 27.78 M | 24.09 M | 0.87× |
| `snake` | 65,536 | 22.34 M | 23.70 M | 1.06× |
| `breakout` | 4,096 | 90.63 M | 415.21 M | 4.58× |
| `breakout` | 16,384 | 131.30 M | **517.02 M** | 3.94× |
| `breakout` | 65,536 | 208.46 M | 403.32 M | 1.93× |

### 3. Bottleneck Profiling & Optimization Pass (`./metalpuffer --profile`)
Initial M4 GPU timestamp profiling (`N = 32768`, `H = 128`, `L = 2`) revealed that `train` accounted for ~86% of iteration time due to: (1) uncoalesced strided column loads in `reduce_bias_grad` (`0.894 ms` per call), (2) separate MinGRU and Highway GEMMs & kernels causing >217 MB/layer DRAM traffic, and (3) software-refined `exp`/`tanh` under global `MTLMathModeSafe`.

Fusing `[W_mg; W_gate] -> W_blk [3H, H]`, fusing `MinGRU + Highway` forward/backward scans with register-level temporal bias accumulation, rewriting bias reductions as 100%-coalesced 2D reductions, and splitting neural (`MTLMathModeFast`) vs physics (`MTLMathModeSafe + Precise`) Metal libraries yielded:
- `reduce_bias_grad`: **`0.894 ms -> 0.016 ms` (56× faster)**
- Minibatch backward pass: **`14.51 ms -> 9.68 ms` (1.50× faster, reaching ~92 GB/s sustained UMA bandwidth)**
- End-to-end training SPS: **+22% to +40%** across all benchmarks.

### 4. End-to-End PPO + MinGRU Convergence & Throughput Benchmarks
All runs use default 2-layer `H = 128` PufferNet (`~102K–157K` params), `epochs = 2`, `minibatches = 4`, `lr = 3e-3` (linear anneal), `gamma = 0.99`, `gae_lambda = 0.95`:

| Benchmark | Config | Wall Time | Total SPS | Rollout SPS | Final Ep Return | Peak Return | Pass Gate | NaNs |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| `squared` (GPU) | `4096 envs, bptt 16, 4M steps` | 4.79 s | **848,681** | 5.54 M | **0.925** | 0.926 | `> 0.85` | 0 |
| `squared` (CPU UMA) | `1024 envs, bptt 16, 2M steps` | 3.83 s | **526,073** | 1.39 M | **0.926** | 0.927 | `> 0.85` | 0 |
| `snake` (GPU) | `4096 envs, bptt 32, 16M steps` | 23.46 s | **687,330** | 4.24 M | **32.334** | 32.834 | `> 2.0` | 0 |
| `breakout` (GPU) | `4096 envs, bptt 32, 24M steps` | 28.89 s | **834,884** | 5.57 M | **20.539** | 20.705 | `> 8.0` | 0 |

---

## Reproducing Results & CLI Reference

```bash
# Build & validate shaders
make clean && make

# Gate 2: fp64 central finite-difference gradcheck
./metalpuffer --test-grad

# Gate 3: CPU/GPU 1,000-step env parity + raw SPS microbenchmark
./metalpuffer --test-env

# GPU per-stage micro-profiler
./metalpuffer --profile

# Gate 4: End-to-end RL convergence benchmarks
./metalpuffer --env squared  --backend gpu --num-envs 4096 --bptt 16 --total-steps 4000000
./metalpuffer --env squared  --backend cpu --num-envs 1024 --bptt 16 --total-steps 2000000
./metalpuffer --env snake    --backend gpu --num-envs 4096 --bptt 32 --total-steps 16000000
./metalpuffer --env breakout --backend gpu --num-envs 4096 --bptt 32 --total-steps 24000000

# Live HTML5 Canvas + SSE Dashboard (open http://127.0.0.1:8080/ in browser)
./metalpuffer --env breakout --backend gpu --num-envs 4096 --bptt 32 --total-steps 24000000 --web 8080

# Async 1-epoch CleanBa double-buffered mode + binary weights checkpointing
./metalpuffer --env snake --backend gpu --num-envs 4096 --bptt 32 --total-steps 16000000 --async --save snake.ckpt
./metalpuffer --env snake --backend gpu --num-envs 4096 --bptt 32 --total-steps 4000000 --load snake.ckpt

# Protein-lite Pareto hyperparameter sweeper (logs to sweeps/<env>_results.jsonl)
./metalpuffer --env squared --backend gpu --num-envs 4096 --total-steps 1000000 --sweep 8
```

### All CLI Flags
- `--env <squared|snake|breakout>` — environment selection (default: `squared`)
- `--backend <gpu|cpu>` — pure Metal GPU or zero-copy UMA GCD ping-pong CPU backend (default: `gpu`)
- `--num-envs <N>` — parallel environments (default: `4096`)
- `--bptt <T>` — rollout & BPTT sequence length (default: `16`)
- `--hidden <H>` — PufferNet hidden width (default: `128`)
- `--layers <L>` — stacked MinGRU + Highway blocks (default: `2`)
- `--epochs <E>` / `--minibatches <M>` — PPO epochs (default: `2`) and sequence minibatches (default: `4`)
- `--total-steps <S>` — environment steps budget (default: `4000000`)
- `--lr`, `--gamma`, `--gae-lambda`, `--clip-coef`, `--vf-coef`, `--ent-coef`, `--max-grad-norm`, `--wd`, `--no-anneal`
- `--async` — enable 1-epoch CleanBa double-buffered overlap
- `--save <path>` / `--load <path>` — flat binary weights arena checkpointing
- `--sweep <trials>` — Protein-lite Pareto frontier hyperparameter sweeper
- `--web <port>` — zero-dependency POSIX HTTP + SSE HTML5 Canvas live dashboard
- `--no-tui` — plain scrolling telemetry lines instead of ANSI single-screen TUI
