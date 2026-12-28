# Engine checks

These checks ask whether the engine computes the right thing. They are not
benchmarks. The recorded values are from a base M4 with 16 GB of memory, macOS
Darwin 25.5.0 and Apple Clang 21.0.0.

## Build and run

```bash
make clean && make
make examples
./metalpuffer --test-grad
./metalpuffer --test-env
python3 -m unittest discover -s bench -p 'test_*.py' -v
```

`make clean && make` builds the trainer and checks the shaders. `make examples`
builds the two C plugins in `examples/`.

With Xcode's offline Metal compiler, `make` builds `default.metallib`. With only
the Command Line Tools, it runs `./metalpuffer --compile-shaders`, which compiles
all 134 pipelines at runtime.

To time the three throughput configurations, turn Low Power Mode off and run the
following. Each build directory needs its own binary, shaders and examples.

```bash
out=$(mktemp -d)
bench/bench.sh -n 3 -o "$out" "current=$PWD"
python3 bench/summarize.py "$out" --md
```

## Gradients

`./metalpuffer --test-grad` compares each kernel with central finite differences
(`eps = 1e-4`) computed on the CPU in 64-bit. The sequences include a reset in the
middle and active policy and value clipping.

| Configuration | Precision | Worst Metric | Status |
|---|---|---:|:---:|
| `flash_ppo_train_h64_f16` kernel (`disc(5)` & `cont_tanh(3)`) | FP16→FP32 | `grad_relL2 = 3.784e-04 / 3.133e-04`, `met ≤ 3.1e-05` | PASS |
| `flash_ppo_train_h128_f16` kernel (`disc(5)` & `cont_tanh(3)`) | FP16→FP32 | `grad_relL2 = 4.343e-04 / 2.477e-04`, `met ≤ 1.2e-05` | PASS |
| TD3 (`Q1`, `Q2`, `Actor -Q1 + reg`) | FP16→FP64 FD | `Q1 = 6.818e-04`, `Q2 = 1.082e-03`, `Actor = 1.030e-03` | PASS |
| RND (`obs → 64 → 32` + Welford RMS) | FP16 | `99.4%` MSE drop (`0.1389→0.00084`), `467.9×` OOD ratio | PASS |
| `sgm_64x64_bias_silu_f16` multi-tile (`137×128×132`) | FP16→FP32 | `max_pre = 4.303e-04`, `max_out = 3.724e-04` | PASS |
| `sgm_64x64_dx_f16` fused accum+SiLU (`137×128×76`) | FP16→FP32 | `max_err = 1.489e-04` | PASS |
| `sgm_splitk_dw_db` (`32×32` & `64×64`, `sk=4..8`) | FP16→FP32 | `max_dW = 9.970e-07`, `max_db = 4.356e-06` | PASS |
| Single-kernel rollout (`H=64` & `H=128`, `L=2`) | FP16→FP32 | `val ≤ 9.54e-07`, `lp ≤ 1.19e-07`, `0` mismatches | PASS |
| Entity Permutation Invariance & empty slots ignored (Cross + Self-Attn) | FP32 / FP16 | `perm = 1.455e-10 / 0.000e+00`, `leak = 0.000e+00` | PASS |
| `entity_self_attn(ego=4, K=4×4, d=8, h=2) + mlp` | FP32 / FP16 | `max_rel = 2.357e-05` / `rel_l2 = 1.059e-03` | PASS |
| `entity_attn(ego=4, K=4×4, d=8, h=2) + mlp` | FP32 / FP16 | `max_rel = 2.153e-05` / `rel_l2 = 2.092e-03` | PASS |
| `mlp(L=2, H=16) + symlog` (`sgm` in FP16) | FP32 / FP16 | `max_rel = 2.432e-05` / `rel_l2 = 1.032e-03` | PASS |
| `discrete(4)` | FP32 / FP16 | `max_rel = 1.240e-05` / `rel_l2 = 6.183e-04` | PASS |
| `multidiscrete(5,2,3)` | FP32 / FP16 | `max_rel = 1.674e-05` / `rel_l2 = 7.413e-04` | PASS |
| `continuous(3) + log_std` | FP32 / FP16 | `max_rel = 1.430e-05` / `rel_l2 = 6.938e-04` | PASS |
| `continuous_tanh(3) + Jacobian` | FP32 / FP16 | `max_rel = 1.808e-05` / `rel_l2 = 6.549e-04` | PASS |
| `mask + symlog + MD(5,2)` | FP32 / FP16 | `max_rel = 9.112e-06` / `rel_l2 = 7.149e-04` | PASS |
| `conv2d(2x4x4+4) + symlog` (MPS GEMM) | FP32 / FP16 | `max_rel = 3.593e-05` / `rel_l2 = 1.966e-03` | PASS |
| `ctde_critic(obs=8, cobs=12) + symlog` (`sgm` in FP16) | FP32 / FP16 | `max_rel = 1.772e-05` / `rel_l2 = 8.244e-04` | PASS |
| `kl_ppo + mask + MD(5,2)` / `kl_ppo + cont_tanh(3)` | FP32 / FP16 | `max_rel = 2.345e-05` / `rel_l2 = 1.993e-03` | PASS |
| `bc_loss + mask + MD(5,2)` / `bc_loss + cont_tanh(3)` | FP32 / FP16 | `max_rel = 4.744e-05` / `rel_l2 = 6.555e-04` | PASS |

## Games on the CPU and GPU

`./metalpuffer --test-env` runs 1,000 steps in 64 games with the same seeds and
actions on both. The largest difference in observations, rewards and episode ends
was 0 in every row.

| Check | Episodes | Largest difference |
|---|---:|---:|
| Squared | 1022 of 1022 | 0 |
| Snake | 3149 of 3149 | 0 |
| Mini Breakout (built-in) | 1102 of 1102 | 0 |
| `physics2d.h`, 3 bodies, 200 steps (circles, box, current, spring, distance sensors) | | 0 |
| `xpbd.h`, 3-link chain, 600 substeps (hinges, limits, friction) | | 0 |

## Inference runtimes

`runtime/puffernet.h` was compiled with `clang -std=c11 -O3 -Wall -Wextra -Werror`
and timed on one M4 CPU core. Its vector `exp`, `sigmoid` and `tanh` agree with
the system math library to 1 or 2 units in the last place (`exp4` relative
2.53e-07, `sigmoid4` and `tanh4` absolute 1.19e-07). Hidden size is 128, or 64
for the entity network.

| Model (`H=128` / Entity `H=64`) | Mode | Time per step | Steps per second, one core | Against plain C | Largest difference | Different actions |
|---|---|---:|---:|---:|---:|:---:|
| `MinGRU (L=2)` | Scalar C11 (baseline) | `24.26 µs/step` | `41,220 steps/s` | `1.0×` | — | — |
| `MinGRU (L=2)` | NEON, one agent | `5.16 µs/step` | `193,753 steps/s` | `4.7×` | `4.77e-07` | `0` |
| `MinGRU (L=2)` | NEON, 64 agents | `2.49 µs/agent` | `401,518 steps/s` | `9.7×` | `4.77e-07` | `0` |
| `Entity-Attn (4H, d=64)` | NEON, one agent | `2.74 µs/step` | `365,000 steps/s` | — | `perm = 1.49e-08` | `0` |
| `MLP (L=1)` | NEON, one agent | `1.61 µs/step` | `621,601 steps/s` | `15.1×` | `1.43e-06` | `0` |
| `MLP (L=1)` | NEON, 64 agents | `0.61 µs/agent` | `1,629,494 steps/s` | `39.8×` | `1.43e-06` | `0` |

The JavaScript runtime gave the same actions from `.json` and `.mpw` files. The
largest differences were 1.40e-08 for entity attention, with 0.00e+00 when slots
were reordered, 1.19e-07 for MinGRU and 4.77e-07 for MLP.

For version 5 files with entity self-attention, `.mpw` and `.json` differ by at
most 1.2e-09. Reordering slots changes the C11 result by at most 3.0e-08 and the
JavaScript result by 0. The raft demo's policy takes 5.65 µs per step on one core.

## FlashPPO with 128 units

`flash_ppo_train_h128_f16` uses 512 threads and 26.75 KB of threadgroup memory. Its
gradients are correct (relative error 4.3e-04 and 2.5e-04), but at this size
the arithmetic is the limit, not memory. Training Mini Breakout (built-in) took
22.8 ms per iteration with it and 22.1 ms without, so it stays off unless you set
`MP_FLASH128=1`. The 64-unit version is always on.
