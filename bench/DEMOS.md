# Demo games

The walker, quadrotor, raft, cargo rescue, point mass, predator and prey, Duel Arena
and co-op gather games are our own. They show what the engine can do. **They are not
benchmarks**, because nobody else has results on them (gate 1 of the
[rules](../BENCHMARK_RULES.md)). Squared, Snake and Mini Breakout (built-in) are also
our own versions.

Most rows are single runs, scored from the training log (gates 2 and 3). They
were measured on a base M4 with 16 GB and earlier versions of the engine. The
[guides](../docs/guides.md) have the commands.

## Recorded runs

SPS is steps per second. `pk` is the best value during training, so it flatters the
result.

| Benchmark | Arch / Mode / Features | Wall Time | Total SPS | Train Metric | Eval / Notes | NaNs |
|---|---|---:|---:|---|---|---:|
| `squared` + GPU RND Curiosity (`H=64`) | FlashPPO + Native GPU RND, `rnd=0.002, 8192×16, 20M` | 1.06 s | 18,849,756 | 0.925 (pk `0.926`) | Zero-MPS FP16 RND predictor + running Welford RMS | 0 |
| `gpu_quadrotor.metal` (FlashPPO, `H=64`) | FlashPPO + Squashed Tanh + RMS + Symlog, `8192×16, ep=2` | 0.65 s | 18,710,222 | 38.57, `100.0%` alive, `5.15` wp | +40% faster than unfused (`13.40M → 18.71M`) | 0 |
| `squared` (GPU MLP-1, `H=128`) | SRAM-Pinned Rollout + Zero-MPS, `8192×16, 16M, ep=1` | 1.63 s | 9,911,232 | 0.925 (pk `0.926`, `len 7.5`) | `r=2.61ms`, `t=10.56ms` (+29% vs unfused) | 0 |
| `gpu_predator_prey.metal` (Co-Evolve ×2) | SRAM-Pinned + 2 Policies, `H=128, 4096×32, 8M, ep=1` | 0.88 s | 9,228,957 | 2 independent nets (`catch=0.992`) | +33% vs unfused SGM+MPS | 0 |
| `gpu_quadrotor.metal` (`H=128`) | SRAM-Pinned + Squashed Tanh + RMS + Symlog, `4096×32, ep=2` | 1.46 s | 5,581,485 | `100.0%` alive (`diff→1.00`: `99.4%`, `4.53` wp) | +37% vs MPS backward (`4.08M` → `5.58M`) | 0 |
| `gpu_sandbox_coop.metal` (Entity Attn) | Zero-MPS Split-K, `d=32, H=64` / `d=32, H=128` (`ep=1`) | 2.25 s / 2.92 s | 3,590,586 / 2,783,808 | `99.4%–100.0%` clear, `2.77×` OOD | `--entity-self-attn`: `489K` env-SPS (`3.91M` tok/s, `100%` clear) | 0 |
| Several Macs, tested on one Mac over loopback | `sync` (2R/4R + Chan RMS), `DiLoCo` (`β=0.5`), `pbt` (async 4K vs 2K) | 0.31–0.72 s | 12.7M–25.6M in total, all on one Mac | `r0 == r1 == r2 == r3` bit-identical | `sync=0.10–0.49ms`, 15 PBT copies, 0 deadlocks | 0 |
| `squared` (GPU MinGRU, `L=2 H=128`) | Zero-MPS FP16, `8192×16, 4M, ep=1` | 2.08 s | 1,949,826 | 0.924 (pk `0.925`, `len 7.6`) | Full recurrent MinGRU+Highway, 0 MPS calls | 0 |
| `gpu_pointmass.metal` (Off-Policy FastTD3) | GPU FastTD3, `H=128, 1024×4, replay=512K, 4M` | 2.65 s | 1,507,621 | 54.71 (pk `57.77`) | Private GPU replay + Twin-Q + pre-tanh reg | 0 |
| `ocean_coop_gather.dylib` (CPU MLP-1) | `MTLSharedEvent + CTDE(18/22) + Curriculum + MD(5,2)+mask, 2048×32, 6M` | 4.41 s | 1,368,117 | `diff: 0.00→1.00`, `rescue=1.000` | 5.244 (pk `5.300`), 2.38× speedup | 0 |
| `gpu_quadrotor.metal` (Off-Policy FastTD3) | GPU FastTD3, `H=128, 1024×4, replay=512K, 6M` | 7.32 s | 820,051 | 30.91 (pk `31.48`), `3.25` wp, `98.6%` alive | 4× fewer env steps than PPO | 0 |
| `snake` Hybrid Conv2D (`MLP-1` / `MinGRU`) | `MPS-GEMM Conv2D 3×12×12+16 + symlog, 4096×32, 16M, ep=1` | 29.24 s | 551,371 | 22.459 (`MinGRU ep=2`: 29.977, pk `30.359`) | `MinGRU ep=1`: 471K SPS (`23.84` food/ep) | 0 |
| `gpu_coop_raft.metal` (`physics2d` + SA) | 2-Agent Rigid-Body Rafting + Entity Self-Attn, `4096×16, 10M` | 18.56 s | 540,166 | `1.72/2` rescued, `74.2%` (pk `79.3%`) clear | `3.24M` entity-tok/s + `1.08M` physics substeps/s | 0 |
| `shm_bridge.dylib` + `mp_shm_client.py` | Zero-Copy POSIX `shm` + Pure Python 3 Stdlib, `64×16, 250K` | 1.33 s | 188,953 | 25.14 (pk `25.33`), `8.32` hits, `100%` hit rate | Zero pip deps, zero serialization, clean unlink | 0 |
| `gpu_walker2d.metal` (XPBD PPO) | xpbd.h Biped, 10 substeps/step, MLP-1 `H=128`, `4096×32, 60M, ep=2` | 14.51 s | 4,137,896 | 2679 (pk `2725`), `44.2 m`, `87.1%` alive | Eval: `2858 ± 340`, `47.5 m`, `92.2%` alive | 0 |
| `gpu_walker2d.metal` (XPBD FastTD3) | GPU FastTD3, `H=128, 1024×4, replay=1M, 8M` | 10.96 s | 730,552 | 1123 (pk `1147`), `14.5 m`, `59.0%` alive | Off-policy baseline on the same robot | 0 |

## Figures from the guides

These were comments beside the commands in the old README.

| Demo | What was recorded |
|---|---|
| Cargo rescue | 1.91M SPS, 20M steps in 10.48 s, difficulty 1.00, 100.0% cleared, 5.00 of 5 crates |
| Quadrotor, PPO | 4.08M SPS, 24M steps in 5.90 s, 99.4% survived the wind, 4.53 waypoints per flight |
| Co-op gather | 1.37M SPS with an MLP and 743K with MinGRU, 6M steps in 4.41 s, rescue rate 1.000 |
| Point mass, PPO | 4.12M SPS, 16M steps in 3.92 s, return 58.66. Copying it with `--bc` took 0.035 to 0.55 s |
| Predator and prey | 6.94M SPS, 16M steps in 2.32 s, two policies |
| Duel Arena, 128 units | 9.95M SPS |
| Mini Breakout (built-in), 128 units | 4.23M SPS, 24M steps in 5.70 s, return 20.18 |
| Snake | 551K SPS with convolution and an MLP. 30.0 food per game with MinGRU, 30.4 at best |
| Walker, PPO | 4.14M SPS, 60M steps in 14.5 s, 41M physics steps per second, 44 m per game, 87% survived. Scored over 500 games: return 2858 ± 340, 47.5 m, 92.2% survived |
| Shared memory bridge | 188,953 SPS with the Python client |
| Scoring a policy | Up to 12.61M SPS. Rollouts alone reached 141M SPS and scoring 130.8M SPS on Squared |
| Squared and Mini Breakout, game steps only | 1.36B to 2.08B SPS and 535M SPS with 16,384 games |
| Averaging weights over loopback | 0.10 to 0.49 ms for policies of 20 to 200 KB |

## Kernel timings

These compare versions of our own kernels. They say nothing about other libraries.

- The single-kernel rollout cut Squared's rollout from 2.82 ms to 0.93 ms, or 3.03×,
  for 131,072 steps.
- Entity attention training went from 171.9 ms to 46.88 ms with 64 channels, 3.67×
  to 4.09× across sizes. With 32 channels it ran at 3.59M SPS with 64 units and 2.78M
  with 128.
- Clipping, AdamW and the weight refresh take 0.010 to 0.017 ms together.

## Entity attention and a plain MLP

Both networks trained for 16M steps with one seed (42) at difficulty 0, with 2 crates
and 1 hazard. They were then scored over 500 games at difficulty 1, with 5 crates and
3 hazards. One seed can't show how reliable the difference is.

| Model (`H=128, L=1`) | Steps to 98%+ Clear (`diff=0.0`) | Trained difficulty (`diff=0.0`: 3 objects) | Unseen difficulty (`diff=1.0`: 8 objects) |
|---|---:|---:|---:|
| Flat MLP (`--entity-obs 0,0,0`) | `7.2M` steps | Return `11.79` · `2.00/2` crates · `100.0%` clear | Return `10.50` · `3.47/5` crates · `31.6%` clear |
| Entity Cross-Attention (`d=64, h=4`) | `2.88M` steps (`2.5×` faster) | Return `12.43` · `2.00/2` crates · `100.0%` clear | Return `21.42` (`+104%`) · `4.85/5` crates · `87.4%` clear (`2.77×`) |
