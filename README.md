# `metalpuffer` — Native Apple Silicon Metal RL Engine

A zero-dependency, high-throughput reinforcement learning engine written in **C11 + Objective-C++ + Metal Shading Language (`.metal`)**, built for Apple Silicon Unified Memory Architecture (UMA) and inspired by [PufferLib](https://github.com/PufferAI/PufferLib).

- **Up to 2.13M End-to-End PPO + MinGRU SPS** (and **2.0B raw env SPS**) on a base **Apple M4 (10-core GPU, 16 GB RAM)** via FP16 mixed-precision Metal kernels, fused simdgroup rollout heads, and 1-deep CPU/GPU command pipelining.
- **Zero Python, PyTorch, MLX, or third-party dependencies.** Compiles strictly with Apple Clang (`clang++ -O3 -std=c++20 -fobjc-arc -Wall -Wextra`) linking only Apple system frameworks (`Metal`, `MetalPerformanceShaders`, `Foundation`, `Accelerate`).
- **Zero dynamic heap or GPU allocations inside the training/rollout hot loop.** Every parameter, gradient, optimizer state, activation, rollout buffer, and `MPSMatrix` / `MPSMatrixMultiplication` descriptor is statically allocated at startup.
- **100% verified:** Dual FP32 (`3.17e-5` max rel err) & FP16 (`1.08e-3` rel L2 err) central finite-difference `fp64` gradcheck, bit-exact `0.00e+00` CPU/GPU environment parity over 1,000 steps, and full end-to-end RL convergence across `squared`, `snake`, and `breakout`.

---

## Architecture

### 1. Static Contiguous UMA Arenas (`src/arena.hpp`)
Seven 256-byte-aligned bump-allocated `MTLResourceStorageModeShared` arenas (`weights_fp32`, `weights_fp16`, `grads_fp32`, `opt_m`, `opt_v`, `activations`, `rollout`) are built via a two-phase startup:
1. Register all tensors and compute aligned offsets.
2. Perform **one** `[device newBufferWithLength:total options:MTLResourceStorageModeShared]` per arena and bind all tensor offsets + direct host pointers.

Because `weights_fp32`, `weights_fp16` (exact 1:1 mirror at half byte offset), `grads_fp32`, `opt_m`, and `opt_v` are flat contiguous buffers, **global L2 gradient norm clipping + AdamW + inline FP16 weight shadow update + zero-grad** executes as a single kernel launch over `total_params` (`0.017 ms` on Apple M4).

### 2. Mixed-Precision FP16 Fused PufferNet (`src/network.mm`, `shaders/puffernet.metal`)
- **Mixed-Precision Design (`--fp16` default, `--fp32` toggle):**
  - Activations (`t_obs`, `t_enc_u`, `t_layer_in`, `t_blk_proj`, `t_mg_out`, `h_state`, backward activation grads) use **`float16`**, cutting UMA DRAM traffic in half (`~92%` bandwidth-bound on Apple M4).
  - Master weights, AdamW moments, GAE, PPO log-softmax/ratios, and all `dW`/`db` accumulations remain in **`float32`** via `MPSMatrixMultiplication` (`FP16 × FP16 → FP32`).
  - **O(1)-Scaled Backward Pass:** Instead of dividing per-sample PPO gradients by `N = 32,768` at the top of backward (which pushes `fp16` gradients into subnormal underflow), `ppo_loss_grad_p1_f16` emits O(1) gradients and `MPSMatrixMultiplication` divides by `N` via `alpha = 1.0 / N` directly into `float32` `dW` (and `reduce_bias_p2` scales `db` by `1 / N`) — zero dynamic loss scaling, zero underflow, zero NaNs.
- **Stacked Fused `[MinGRU + Highway]` Blocks (`--layers`, default `2`):**
  - Fused projection `W_blk [3*H, H]` computes `[z_logit, h_tilde_raw, gate_pre]` in a **single** `MPSMatrixMultiplication` per layer.
  - **Rollout (`T = 1`):** `mingru_highway_step_fwd_f16` (`half4`) updates hidden state `[B, H]` with inline `done[b] == 1` reset and Highway carry residual, followed by **fused simdgroup Actor+Critic heads + PCG32 sampling** (`heads_sample_rollout_f16`, using hardware `simd_sum` — eliminating 64 tiny MPS GEMM dispatches per rollout).
  - **Training (`T = bptt`):** `mingru_highway_scan_fwd_f16` and `mingru_highway_scan_bwd_f16` use low-register `half2` DRAM I/O with full `float32` recurrence math and register-fused temporal bias accumulation before a coalesced 2-stage reduction (`0.016 ms`).
- **Dual-Precision Metal Shader Compilation (`src/metal_ctx.hpp`):** Neural/PPO shaders compile with `MTLMathModeFast` (hardware fast transcendentals), while GPU environment physics compiles with `MTLMathModeSafe` + `MTLMathFloatingPointFunctionsPrecise` for bit-exact `0.00e+00` CPU/GPU parity.

### 3. 1-Deep CPU/GPU Pipelining & Dual Environment Backends (`src/ppo.mm`)
- **`--backend gpu`:** Encodes the **entire $T$-step rollout** (policy forward → fused simdgroup heads/sample → direct FP16 GPU env step) + bootstrap into a **single `MTLCommandBuffer`**, and overlaps iteration `it + 1` CPU encoding with iteration `it` GPU execution via double-buffered `perm[2]` and `metrics[2]` — driving `sync_ms` down to **`0.02–0.41 ms`** with 100% exact FIFO synchronous RL semantics.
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

If Xcode's offline Metal compiler (`xcrun metal` / `metallib`) is installed, `make` builds `default.metallib`; on CommandLineTools-only macOS, `make` validates all 51 compute pipelines via Metal's runtime compiler (`./metalpuffer --compile-shaders`) with zero warnings.

---

## Benchmarks (Measured on Apple M4, 16 GB Unified Memory)

**Test Machine:** Apple M4 (4P + 6E CPU cores, 10-core Apple M4 GPU, 16.0 GB LPDDR5X Unified RAM, macOS Darwin 25.5.0 arm64, Apple Clang 21.0.0)

### 1. Numerical Gradient Verification (`./metalpuffer --test-grad`)
Central finite differences (`eps = 1e-4`) computed in CPU `double` (`fp64`) against Metal backward across `T = 16` with mid-sequence `done = 1` resets and active PPO policy/value clipping:

- **FP32 Full Precision:** Forward `|diff| = 2.009e-08`, worst elementwise `max_rel_err = 3.166e-05` (`< 1e-3` **PASS**), worst `rel_l2_err = 2.960e-07`
- **FP16 Mixed Precision (O(1) scaled):** Forward `|diff| = 1.554e-06`, worst `max_abs_err = 1.939e-05`, worst `rel_l2_err = 1.083e-03` (`< 5e-3` **PASS**)

| Tensor | Elems | FP32 MaxRelErr | FP16 MaxAbsErr | FP16 RelL2Err | Status |
|---|---:|---:|---:|---:|:---:|
| `W_enc` | 128 | `4.654e-06` | `5.087e-06` | `7.726e-04` | PASS |
| `b_enc` | 16 | `3.728e-06` | `6.106e-06` | `9.539e-04` | PASS |
| `L0.W_blk (MG+HW)` | 768 | `3.127e-06` | `2.905e-06` | `6.494e-04` | PASS |
| `L0.b_blk (MG+HW)` | 48 | `8.685e-06` | `6.342e-06` | `8.091e-04` | PASS |
| `L1.W_blk (MG+HW)` | 768 | `8.016e-06` | `3.443e-06` | `5.438e-04` | PASS |
| `L1.b_blk (MG+HW)` | 48 | `3.166e-05` | `1.125e-05` | `5.679e-04` | PASS |
| `W_actor` | 64 | `2.489e-06` | `4.028e-06` | `4.938e-04` | PASS |
| `b_actor` | 4 | `7.182e-07` | `9.053e-06` | `1.843e-04` | PASS |
| `W_critic` | 16 | `6.619e-07` | `4.510e-06` | `3.849e-04` | PASS |
| `b_critic` | 1 | `8.174e-08` | `1.939e-05` | `1.083e-03` | PASS |
| `d_h0 (T=16)` | 128 | `1.179e-06` | `9.795e-07` | `3.246e-04` | PASS |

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

### 3. M4 GPU Per-Stage Profile: FP32 vs FP16 Mixed-Precision (`./metalpuffer --profile`, `N = 32768, H = 128, L = 2`)

| GPU Stage (per minibatch) | FP32 Full | FP16 Mixed | Speedup |
|---|---:|---:|---:|
| **Train Forward (total)** | `7.190 ms` | **`4.181 ms`** | **1.72×** |
| └ `Enc GEMM [32768×40 → 128]` | `0.333 ms` | `0.144 ms` | 2.31× |
| └ `Blk GEMM [32768×128 → 384]` (1L) | `1.406 ms` | `0.983 ms` | 1.43× |
| └ `fused MG+HW scan` (1L) | `1.299 ms` | `0.766 ms` | 1.70× |
| **Train Backward (total)** | `12.020 ms` | **`7.727 ms`** | **1.56×** |
| └ `fused HW+MG scan` (1L) | `2.313 ms` | `1.231 ms` | 1.88× |
| └ `Blk dW GEMM [384×32768 @ 128]` (1L) | `1.121 ms` | `0.977 ms` | 1.15× |
| └ `Blk dX GEMM [32768×384 @ 128]` (1L) | `1.186 ms` | `0.915 ms` | 1.30× |
| **Grad Norm + AdamW + FP16 Shadow** | `0.016 ms` | **`0.017 ms`** | 1.00× |

### 4. End-to-End PPO + MinGRU Convergence & Throughput Benchmarks (Apple M4)
All runs use 2-layer `H = 128` PufferNet (`~102K–157K` params), `minibatches = 4`, `lr = 3e-3` (linear anneal), `gamma = 0.99`, `gae_lambda = 0.95`:

| Benchmark | Mode / Epochs | Wall Time | Total SPS | Rollout SPS | Final Ep Return | Peak Return | Pass Gate | NaNs |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| **`breakout` (GPU FP16)** | `4096×32, 24M, epochs=1` | **11.34 s** | **2,126,225** | 7.87 M | **19.062** | 19.697 | `> 8.0` | 0 |
| **`squared` (GPU FP16)** | `4096×16, 4M, epochs=1` | **1.92 s** | **2,117,515** | 8.31 M | **0.924** | 0.926 | `> 0.85` | 0 |
| **`snake` (GPU FP16)** | `4096×32, 16M, epochs=1` | **10.43 s** | **1,545,842** | 5.45 M | **29.947** | 29.947 | `> 2.0` | 0 |
| **`squared` (CPU UMA FP16)** | `1024×16, 2M, epochs=1` | **2.88 s** | **698,905** | 1.41 M | **0.925** | 0.926 | `> 0.85` | 0 |
| `breakout` (GPU FP16) | `4096×32, 24M, epochs=2` | 19.74 s | **1,221,652** | 8.30 M | **20.723** | 21.055 | `> 8.0` | 0 |
| `squared` (GPU FP16) | `4096×16, 4M, epochs=2` | 3.43 s | **1,185,947** | 8.10 M | **0.926** | 0.926 | `> 0.85` | 0 |
| `snake` (GPU FP16) | `4096×32, 16M, epochs=2` | 16.96 s | **950,430** | 5.20 M | **35.375** | 36.090 | `> 2.0` | 0 |
| `squared` (GPU FP32) | `4096×16, 4M, epochs=2` | 5.03 s | 808,192 | 5.12 M | 0.926 | 0.926 | `> 0.85` | 0 |

---

## Reproducing Results & CLI Reference

```bash
# Build & validate all 51 Metal compute pipelines
make clean && make

# Gate 2: Dual FP32 + FP16 central finite-difference fp64 gradcheck
./metalpuffer --test-grad

# Gate 3: CPU/GPU 1,000-step env parity + raw SPS microbenchmark
./metalpuffer --test-env

# GPU FP32 vs FP16 per-stage micro-profiler
./metalpuffer --profile

# 2.1M+ SPS FP16 runs (PufferLib 1-epoch regime)
./metalpuffer --env squared  --backend gpu --num-envs 4096 --bptt 16 --epochs 1 --total-steps 4000000
./metalpuffer --env squared  --backend cpu --num-envs 1024 --bptt 16 --epochs 1 --total-steps 2000000
./metalpuffer --env snake    --backend gpu --num-envs 4096 --bptt 32 --epochs 1 --total-steps 16000000
./metalpuffer --env breakout --backend gpu --num-envs 4096 --bptt 32 --epochs 1 --total-steps 24000000

# 2-epoch high-sample-efficiency FP16 runs (default --epochs 2)
./metalpuffer --env squared  --backend gpu --num-envs 4096 --bptt 16 --total-steps 4000000
./metalpuffer --env snake    --backend gpu --num-envs 4096 --bptt 32 --total-steps 16000000
./metalpuffer --env breakout --backend gpu --num-envs 4096 --bptt 32 --total-steps 24000000

# Live HTML5 Canvas + SSE Dashboard (open http://127.0.0.1:8080/ in browser)
./metalpuffer --env breakout --backend gpu --num-envs 4096 --bptt 32 --epochs 1 --total-steps 24000000 --web 8080

# Async 1-epoch CleanBa double-buffered mode + binary weights checkpointing
./metalpuffer --env snake --backend gpu --num-envs 4096 --bptt 32 --async --total-steps 16000000 --save snake.ckpt
./metalpuffer --env snake --backend gpu --num-envs 4096 --bptt 32 --total-steps 4000000 --load snake.ckpt

# Protein-lite Pareto hyperparameter sweeper (logs to sweeps/<env>_results.jsonl)
./metalpuffer --env squared --backend gpu --num-envs 4096 --total-steps 1000000 --sweep 8
```

### All CLI Flags
- `--env <squared|snake|breakout>` — environment selection (default: `squared`)
- `--backend <gpu|cpu>` — pure Metal GPU or zero-copy UMA GCD ping-pong CPU backend (default: `gpu`)
- `--fp16` / `--fp32` — mixed-precision FP16 (default) or full FP32 execution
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
