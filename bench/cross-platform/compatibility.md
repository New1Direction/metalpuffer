# MetalPuffer and PufferLib 5.0: compatibility matrix

This file records what each engine actually computes for the benchmark workloads. Each item was read in the source
at the revisions below. File and line references for PufferLib are relative to its repository root. References for
MetalPuffer are relative to this repository.

## Revisions

| | Repository | Revision | Notes |
|---|---|---|---|
| PufferLib | https://github.com/PufferAI/PufferLib | `64e45702080a4fd60873ba0fbd0de6f08a16520b` (branch `5.0`, 2026-12-09) | Head of `5.0`, which is also the default branch, as of 2026-12-15. The newest tag, `5.0-experiments` (89414204ce85, 2026-09-13), is older. MIT license. |
| MetalPuffer | this repository | `4df2a6f2745e45a110574d662c6019c99f1531c0` | The [final benchmark revision](https://github.com/New1Direction/metalpuffer/commit/50cf9d99d7d010c50ba4bb1b6f4f1d311a39f5dc) preserves the original branch tip. |

The PufferLib files the reference checker compiles are copied verbatim under `reference/pufferlib/`. Their SHA-256
hashes are in `reference/MANIFEST.sha256`, and every parity run checks them.

## 1. Environments

### Breakout

There are four Breakout implementations, and only two of them are the same task.

| | PufferLib CUDA env | PufferLib CPU env | MetalPuffer `--env breakout` | MetalPuffer `puffer_breakout` (the port) |
|---|---|---|---|---|
| Source | `ocean/breakout/breakout.cu` | `ocean/breakout/breakout.h` | `shaders/envs.metal:344-498` | `examples/puffer_breakout.metal` |
| Built by | `./build.sh breakout --cu` | `./build.sh breakout` | built in | `--env-metal examples/puffer_breakout.metal` |
| Observations | 118 (bf16) | 118 | 37 | 118 bf16 values. The default fp16 buffer rounds those below 2^-14 by under 3e-8 (0.4-2.3% of transitions touch one); fp32 holds all exactly |
| Bricks | 6×18 = 108 | 108 | 4×8 = 32 | 108 |
| Actions | 3 (noop, left, right) | 3 | 3 | 3 |
| Frameskip | 3, inside the env | 3 | none | 3, inside the env |
| Reward | 7, 4 or 1 points per brick, by row pair | same | +1 per brick, +5 clear, −1 miss | same as CUDA |
| Lives | 6 balls (`num_balls` from 5 down to −1) | same | 1 | same as CUDA |
| Episode end | all balls lost, or score 864 (two boards) | same | 1000 steps, or 400 without a hit | same as CUDA |
| Env RNG | xorshift32, env i seeded i+1, ignores `seed` | `rand_r`, seeded with the env index | PCG32 from the training seed | xorshift32, env i seeded i+1 |

- **Same task: the PufferLib CUDA env and the port.** The port follows `breakout.cu` operation by operation (see "Parity" below).
- **Not the same task: MetalPuffer's built-in Breakout.** Its existing benchmark numbers (`bench/RESULTS.md`, workload C) are therefore not comparable with PufferLib Breakout numbers.
- **The CUDA and CPU PufferLib envs also differ:**
  - `TICK_RATE` is written `(1.0f / 60.0f)` in the `.cu` and `1.0f/60.0f` without parentheses in the `.h`. So `x * TICK_RATE` becomes `x * 1.0f / 60.0f`, which rounds differently.
  - The `.h` uses double-precision `M_PI` and `rand_r`, and integer division in `reset_round`.
  - The `.h` writes observation slots 8 and 9; the `.cu` does not (next section).
  - Results from `./build.sh breakout` (CPU env) and `./build.sh breakout --cu` must never be mixed.

#### Observation layout (`breakout.cu:170-217`)

| Slots | Content | Normalization |
|---|---|---|
| 0, 1 | paddle x, y | /576, /330 |
| 2, 3 | ball x, y | /576, /330 |
| 4, 5 | ball vx, vy | /512 |
| 6 | balls fired | /5 |
| 7 | score | /864 |
| 8, 9 | **always 0 in the CUDA env** (see below) | |
| 10-117 | brick destroyed (1) or alive (0) | |

**Upstream defect, reproduced on purpose:**
- The coalesced observation write `gpu_breakout_compute_observations_coop` (`breakout.cu:192-217`) has 8 lanes write scalars 0-7 and the bricks. Nothing writes slot 8 (`num_balls/5`) or slot 9 (`paddle_width/62`).
- The single-thread function that would write them (`breakout.cu:170-190`) is not called by any kernel (`breakout.cu:563-567`, `596-600`).
- The trainer zeroes the observation buffer once (`src/pufferl.cu:1884`), so both slots read 0 for the whole run.
- The port writes 0 there, so the agent sees what PufferLib's agent sees: it cannot observe lives or paddle width. The reference test asserts this (`tests/test_breakout_ref.c`).

#### Parity of the port

The parity harness is `parity/breakout_parity.mm`, sharing `parity/parity_core.hpp` with the CUDA harness. It compares the port with `breakout.cu` compiled verbatim for the CPU (`reference/`). Results are in `results/parity/`.

- **Logic.** The reference is built with contraction (`-ffp-contract=fast`), because the Metal compiler fuses multiply-adds, is given the GPU's `sin`/`cos` values and flushes subnormals to zero, as Apple GPUs do. Under those conditions every compared transition is bit-identical in state, reward and terminal flag, in lockstep, in adversarial edge states and in free-running trajectories. Observations are bit-identical in fp32 buffers; in the default fp16 buffer, values below 2^-14 differ by under 3e-8 (see the table above).
- **Numerics.** Without that matching, there are three sources of difference:
  1. Metal's `precise::sin`/`cos` are not correctly rounded on about 46% of paddle angles, with errors up to 3 ulp. The host libm is almost always correctly rounded.
  2. The Metal compiler fuses multiply-adds even in safe math mode.
  3. Apple GPUs flush subnormal floats to zero, while CUDA keeps them by default.

  Discrete outcomes (rewards, bricks, lives, terminals) never differed on natural trajectories. Trajectories still diverge at the first launch, because the launch angle's sine differs by 1 ulp. After that the two runs are different samples from the same distribution, which the free-running equivalence tests check.
- **CUDA.** On the RTX 5090, `cuda/breakout_parity_cuda.cu` found float differences with nvcc’s default fusion, so the original bitwise gate failed. Disabling fusion on both sides gave bitwise agreement. The training build passed the separate discrete check. [Both readings](RESULTS.md#4-numerical-parity-results) are reported under amendment 8.
- **Latest Metal battery (measured).** It ran on the M4 with `parity/run_breakout_parity.py --backend metal` at commit fe02822. Its report is `results/parity/breakout/metal/20261216T144129Z-fe02822/parity_report.json`.
  - **Matched:** 134,217,728 transitions with the contracting reference, matched `sin`/`cos` and flushed subnormals, all bit-identical in state, reward and terminal flag: 67,108,864 in 8 lockstep runs and 67,108,864 free-running, plus 933,888 in adversarial edge states. The report's `matched_lockstep_transitions`, 69,206,016, also counts the strict-reference run: 2,097,152 transitions, measured rather than expected to match, of which 107,965 differed in float values. The battery's summary now counts only the runs expected to match.
  - **Natural lockstep:** 33,554,432 transitions without that matching. No reward, brick, life or terminal differed; 1,044,394 transitions differed only in float values.
  - **Free-running equivalence:** 22 tests of per-env and per-episode statistics, with margins of ±2% of the reference mean and Holm's correction across the 22:
    - 11 were shown equivalent, and none was shown different;
    - 11 were inconclusive: neither shown within ±2% nor shown different;
    - 2 per-episode tests were not run, because the tracker policy finished fewer than 1,000 episodes (748 and 723).
  - The counts and verdicts are the same as the battery at commit 41de49e.
- **Env-only throughput (measured).** The battery's speed run steps 4,096 envs of the port with uniform random actions and no policy. It encodes 4,096 steps in one Metal command buffer, one dispatch per step. The median of 5 timed blocks was 381.8M transitions/s (1.15G frames/s). It then replays the timed steps one by one from the same start state; the final state was bit-identical. The CUDA harness ran the same mode on the RTX 5090 using a CUDA graph per block. Its measured median was 960.2M transitions/s (2.88G frames/s).

### Squared

| | PufferLib `ocean/squared/squared.h` | MetalPuffer `puffer_squared` (the port) | MetalPuffer `--env squared` |
|---|---|---|---|
| Source | `ocean/squared/squared.h` | `examples/puffer_squared.metal` | `shaders/envs.metal:52-153`, `shaders/common.h:52-55` |
| Implementation | **CPU only**: no `.cu`. OpenMP threads step the envs, with host↔device copies and a stream synchronisation every step | GPU kernel | GPU kernel |
| Grid | 11×11, agent starts at the centre | same | 11×11 |
| Observation | the 121 cells as bytes (empty 0, agent 1, target 2) | the same 121 values, stored as fp16 or fp32 | 16 engineered features |
| Actions | 5: noop, down, up, left, right (`squared.h:18-22`) | same order | 4: up, down, left, right (no noop) |
| Reward | +1 on reaching the target; −1 when time runs out (tick > 33) **or on stepping off the grid**, checked before the target; nothing per step | same | −0.01 per step, +1 on the target; moves are clamped at the walls |
| Episode end | target, timeout at 34 steps, or leaving the grid | same | target, or truncation at 64 steps |
| Target placement | `rand_r() % 121`, redrawn while it is the centre; glibc's generator on Linux; env i's generator starts at i whatever the run seed | same: glibc's algorithm, same seeding | PCG32 |

**Parity of the port.** `parity/squared_parity.mm` compares it with `squared.h` compiled unmodified (`reference/squared_ref.c`, with glibc's `rand_r`). Every observation value, reward, terminal and episode record was bit-identical:
- 17,583,712 transitions on the Apple M4, with fp16 and fp32 observations. They include every combination of agent cell, target cell, tick and action (2,468,400 transitions), and a run whose env count leaves the last threadgroup partly empty.
- The machine-readable report, from `parity/run_squared_parity.py` at commit fe02822: `results/parity/squared/metal/20261216T144108Z-fe02822/parity_report.json`.

Squared’s state has no floating point, so the rounding differences seen in Breakout do not arise here. Upstream steps Squared on the CPU.

MetalPuffer's built-in Squared is a different task. Even with the port, a Squared comparison measures PufferLib's CPU-env path, with its round trip through host memory every step, against a GPU env. That is a real difference between the engines, and it is reported as one.

### Admiral

PufferLib's Admiral has a native CUDA env (`ocean/admiral/admiral.cu`) and a CPU env (`admiral.h`):
- two teams of 5 ships;
- 188 fp32 observations per team;
- 15 discrete action branches per team: rudder 5, sail 5 and fire 3 for each ship, 65 logits in all.

| Question | Finding |
|---|---|
| Can PufferLib train it on its GPU env as configured? | **No.** `pufferl.cu:1842-1845` asserts that GPU envs support neither self-play nor several policies. `config/admiral.ini` sets `num_policies = 2` and `[selfplay] enabled = 1`, so upstream trains Admiral on its CPU env. |
| Can MetalPuffer train it? | **Not without a core change.** Multi-discrete actions are limited to 8 branches and 32 logits in total (`shaders/common.h:35-36`, `ActionSpec::valid` in `src/metal_ctx.hpp`). Admiral needs 15 branches and 65 logits. |
| Reference | `reference/admiral_ref` compiles `admiral.cu` verbatim under the host CUDA emulation. `tests/test_admiral_ref.c` checks values worked out by hand from the source. |
| Port | `examples/puffer_admiral.metal`. It is a separate env, not a MetalPuffer plugin, because the plugin contract cannot express its actions. `parity/admiral_parity.mm` compiles it in safe math mode with precise math functions and drives it the way `pufferl.cu` drives `admiral.cu`. |
| Curriculum | It is global device state (`d_curriculum`), shared by all envs and updated by a single-thread kernel after every step. In the battery, purposeful play first raised the mastered level after 5 steps and reached level 9 of 20 by step 1,024; random and sticky play never moved it. Free-running comparisons are therefore like-for-like only under random and sticky play. |

As configured, neither engine can train Admiral on a GPU env, so the port serves parity and env-only throughput, and MetalPuffer's trainer is not involved. Training it would need two things:
- MetalPuffer's action limits raised, which is a core change for the owner to decide;
- a PufferLib configuration other than upstream's: its CPU env, or self-play turned off.

#### Parity of the port

`parity/run_admiral_parity.py` compares the port with `admiral.cu` compiled verbatim for the CPU (`reference/admiral_ref`). Results are in `results/parity/admiral/`.

- **Logic.** The reference is given the GPU's value of every `sinf`, `cosf`, `hypotf`, `asinf`, `sqrtf`, `fmodf` and `remainderf` call, and flushes subnormals to zero, as Apple GPUs do. Under those conditions every compared value is bit-identical: state, logs, rewards, terminal flags, observations and the shared curriculum. That holds in four settings:
  - in lockstep;
  - with every ship started at a wall;
  - with the curriculum started at its last levels;
  - in free-running trajectories.
- **Numerics.** Without that matching, the values differ for two reasons:
  1. Metal's `precise::sin`, `precise::cos` and `asin` differ from the host libm in 43%, 43% and 39% of calls, by up to 3 ulp. The port computes `hypotf` as the square root of a sum of squares, which differs in 15% of calls, by 1 ulp. `sqrt`, `fmod` and `remainder` never differed.
  2. The Metal compiler fuses multiply-adds even in safe math mode. The port rounds each product explicitly (`ADM_R`), so it matches a reference compiled without contraction. Two runs measured the alternatives, out of 1,048,576 matched transitions each:
     - with those barriers removed, only 3,643 stayed bit-identical;
     - against a reference compiled with contraction (`-ffp-contract=fast` with FMA, as nvcc does by default), 9,626 did.

  No subnormal value appeared in any state, observation or reward, so flushing them changes nothing: a matched run without the flush was bit-identical too.

  In natural lockstep the differences were in float fields only: ship velocity, speed and position (positions by at most 32 ulp), the wind, health, score, rewards, episode returns and observations.
  - No integer or flag field differed: kills, ticks, levels, shot timers and the random generator's state. No terminal flag differed, and the curriculum never differed.
  - One hit differed. In one transition, under sticky play, a cannon hit landed in one implementation and not the other. Every other health difference was at most 5.4×10⁻⁷, and every other reward difference at most 3.9×10⁻⁷.
  - That count came from a rerun of the natural lockstep runs with an instrumented harness, which the battery does not include.

  Trajectories diverge at the reset already: only 67 of 2,048 games start bit-identical. After that the two runs are different samples from the same distribution, which the free-running equivalence tests check.
- **CUDA.** `cuda/admiral_parity_cuda.cu` ran the battery on the RTX 5090. With fusion disabled and the reference using matched math values, every matched run agreed bit for bit. Measured environment throughput was 9.56M agent steps/s. See [section 4](RESULTS.md#4-numerical-parity-results).
- **Latest Metal battery (measured).** It ran on the M4 with `parity/run_admiral_parity.py --backend metal` at commit fbedbc0. Its report is `results/parity/admiral/metal/20261216T205809Z-fbedbc0/parity_report.json`.
  - An earlier battery at commit 4a05e0b (`results/parity/admiral/metal/20261216T190022Z-4a05e0b/`) left out the speed runs because the machine was busy. Every other run's results, and every summary and equivalence test, were the same in both, apart from wall times.
  - **Matched:** 10,223,616 transitions, all bit-identical.
    - 3,932,160 were in lockstep: 1,048,576 per policy, 262,144 with every ship started at a wall, and 524,288 with the curriculum started at mastered levels 19 and 20.
    - 6,291,456 were free-running: 2,048 games for 1,024 steps per policy. No game diverged, so all 356,027 episodes were identical.
  - **Natural lockstep:** 3,276,800 transitions without the matching. 8,585 were bit-identical, and rewards differed in 255,643. No terminal flag differed.
  - **Free-running equivalence:** 15 tests of per-episode statistics: length, kills, each team's return and damage, under each policy. Their margins are ±2% of the reference mean, with Holm's correction.
    - Under random and sticky play the curriculum stayed put, so their 10 tests are like-for-like. 4 found identical samples (lengths and kills), 2 were shown equivalent (damage), 4 were inconclusive (returns), and none was shown different.
    - The returns are inconclusive because of their spread, not because of a difference. Under random play they average 0.51 with an SD of 1.32. With 35,306 episodes per side, the 90% interval of the difference is ±0.016 against a margin of ±0.010, while the measured difference is 7×10⁻¹¹. About 90,000 episodes per side would be needed, and about 420,000 under sticky play, whose returns average 0.19.
    - Purposeful play moved the curriculum, so its 5 tests are not like-for-like and are not counted.
  - **Env-only throughput:** 10.37M agent steps/s, or 5.18M game steps/s, with two ships per game. This is the median of 5 timed blocks of 2,048 steps, with 4,096 agents (2,048 games) under random actions, after a replay check. Each block is one Metal command buffer, and each step dispatches the step, curriculum and observe kernels. The port is compiled as MetalPuffer compiles its envs: safe math mode, precise functions.
- **Upstream behavior the port keeps.**
  - At the last curriculum levels, upstream's GPU and CPU envs assign levels differently. The port follows the GPU env:
    - When the mastered level is 19 of 20, the CPU env puts every game on level 20 (`curriculum_level_for_env`, `admiral.h:149-150`). The GPU env still spreads games 100 and up over levels 1 to 19, because `gpu_curriculum_level_for_env` (`admiral.cu:101-107`) lacks that first line.
    - Once all 20 levels are mastered, the CPU env keeps every game on level 20 (`admiral.h:453-454`). The GPU env cycles games through all levels by the count of finished games (`admiral.cu:666-668`).
    - Play rarely gets there, so the battery starts the curriculum at 19 and at 20 for one run each. Both runs were bit-identical. Two broken ports that take the CPU env's rules are reported by those runs and by no other.
  - A ship sunk during a step still moves and fires later in that step. The step skips ships by `health_old` (`admiral.cu:562`), which is updated only after the step (`admiral.cu:616-618`).
  - The wall rule is rare in natural play: a ship clamped at the edge stops and loses 0.25 health (`admiral.cu:595-606`). Random, sticky and purposeful play gave 86, 36 and 446 wall hits in 1,048,576 transitions each. The wall scenario gives 56,530 and 55,596 in 131,072 transitions.
  - The shared curriculum couples the games: one game's mastery wins change the level that every game is given next.

PufferLib's third native CUDA env, `robot_arm` (a 3,678-line `.cuh` plus a 3D model), was judged too large to port in this work.

## 2. Trainer: PufferLib 5.0 on Breakout versus MetalPuffer

The PufferLib column is the effective configuration: `config/default.ini` merged with `config/breakout.ini` (`src/ini.h`). The MetalPuffer column gives the behavior, and the flag that sets it when one exists.

| Item | PufferLib 5.0 (CUDA, Breakout) | MetalPuffer | Track A |
|---|---|---|---|
| Envs × horizon | 4096 × 32 (`breakout.ini`) | `--num-envs 4096 --bptt 32` | matched |
| Rollouts | floor(55e6 / 131072) = 419, so 54,919,168 steps (`src/pufferl.cu:3057-3061`) | ceil(total / 131072) (`src/ppo.mm:469`); `--total-steps 54919168` gives 419 | matched |
| Minibatches per rollout | int(replay_ratio × 131072 / 65536). Breakout's replay_ratio 1.885 gives 3, an effective replay of 1.5 (`src/pufferl.cu:1500-1503`) | `--minibatches 2 --epochs 1` gives 2, each sample used once | matched only if PufferLib runs with `--train.replay_ratio=1` (2 minibatches) |
| Minibatch content | contiguous agent rows, no shuffling: rows 0-2047, then 2048-4095, … (`src/pufferl.cu:1511-1512`) | random permutation of env columns every epoch (`src/ppo.mm:871-887`) | **differs**. Same coverage at replay 1, different order |
| Policy network | Linear(118→32) with no activation, then 4 MinGRU layers, then one Linear(32→3+1). No biases, 16,192 parameters | SiLU(Linear(118→32)+b), then 4 MinGRU layers, then separate actor and critic heads, with biases (`src/network.mm:1768-1835`) | **differs** |
| MinGRU candidate | h̃ = a+0.5 if a ≥ 0, else σ(a) (`src/algo.cu:248`) | h̃ = tanh(a+b) (`shaders/puffernet.metal:2323`) | **differs** |
| MinGRU state and highway | h = lerp(h, h̃, σ(z)); out = lerp(x, h, σ(s)) | h = (1−z)h + z·h̃; out = g·h + (1−g)·x (`shaders/puffernet.metal:2322-2329`) | same form |
| Recurrent state | zeroed at terminals, carried across rollouts, rounded to bf16 every step in rollout and training (`src/algo.cu:302`) | zeroed at done, carried across rollouts. Stored as fp16 in the rollout, but the training scan keeps fp32 | **differs** (state precision) |
| BPTT | whole 32-step horizon, cut at terminals | whole horizon, cut at done. No gradient into h0 | matched |
| Init | uniform ±gain/√fan_in: encoder gain √2, all else 1, seeds 73.. (`src/algo.cu:193-219`) | orthogonal: encoder √2, gates 1, highway 0.5 with bias −1, actor 0.01, critic 1 (`src/network.mm:942-970`) | **differs** |
| Precision | bf16 weights, activations, rollout buffers, advantages. fp32 GEMM accumulate, master weights and momentum | fp16 activations, observations and weight copy; fp32 master weights, gradients, Adam state, logits, values and GAE | **differs** (bf16 vs fp16) |
| Reward | clamped to [−1, 1] before GAE (`src/pufferl.cu:1485-1487`). Breakout's per-step reward becomes "did any brick break" | not clipped | **differs** (needs a trainer change) |
| GAE | γ 0.9676, λ 0.9829. Recomputed every minibatch from the **current** network's values. The **last step of every horizon gets A = 0** (`src/algo.cu:1643-1685`) | γ, λ by flag. Computed once per rollout from rollout values; the last step bootstraps from V(obs_T) (`shaders/ppo.metal:23-32`) | γ, λ matched; method **differs** |
| Advantage normalization | none (`src/algo.cu:1435`) | always on, per minibatch (`src/ppo.mm:1565`, `shaders/ppo.metal:327-335`) | **differs** (no flag) |
| Policy loss | clipped, clip 0.812 | clipped, `--clip-coef` | matched |
| Value loss | 0.5·max(unclipped, clipped), clip range `vf_clip_coef` 4.98, coefficient 3.47 | 0.5·max(unclipped, clipped), clip range = `clip_coef` (`shaders/ppo.metal:568`), `--vf-coef` | coefficient matched; clip range **differs** (0.812 vs 4.98) |
| Entropy | 0.00489 | `--ent-coef` | matched |
| Optimizer | **Muon** on every weight matrix: global L2 clip 1.108, Nesterov momentum 0.87, 5 Newton-Schulz steps, √max(1, R/C) scale, no weight decay (`src/algo.cu:939-1150`) | **AdamW** (β 0.9/0.999, eps 1e-5, decay 0), global L2 clip `--max-grad-norm` (`shaders/ppo.metal:1035-1051`) | **differs** |
| Learning rate | 0.0627, cosine to 0 over the run (`src/pufferl.cu:1574-1584`) | `--lr`, linear to a 2% floor (`src/ppo.mm:2077-2081`) | **differs**. A Muon learning rate does not carry over to AdamW |
| Action sampling | inverse CDF over softmax, Philox per agent, seed 73 | inverse CDF over fp32 softmax, PCG32 per env | same method, different streams |
| Async | `async=1` by default: training uses data one epoch stale (`src/pufferl.cu:3073-3102`) | off by default; `--async` | matched with `--base.async=0` and no `--async` |
| CUDA graphs | on: whole horizon and whole epoch captured | n/a (Metal command buffers) | engine detail |
| Evaluation | after training, stochastic policy, ≥10,000 episodes on 4096 fresh envs, re-seeded (`src/pufferl.cu:2888-2932`). No argmax | `--eval`, argmax by default, `--stochastic` available | the benchmark uses its own eval protocol for both (BENCHMARK_PLAN.md) |

### Track A classification

Track A matches the **workload**:
- the same environment code (bit-identical logic, see Parity);
- network shape, batch geometry, rollout count, sample use and async off;
- the transferable hyperparameters: γ, λ, policy clip, value coefficient, entropy coefficient and gradient-clip threshold.

It does not match the **learning algorithm**. Muon versus AdamW, the learning rate and its schedule, reward clamping, advantage normalization, the value-clip range, GAE recomputation, the MinGRU candidate, init and precision all differ. Track A throughput therefore compares the same workload. Track A learning curves compare two different algorithms on the same task, and are reported that way.

## 3. Throughput accounting: ways a number can overstate the work

| Risk | PufferLib 5.0 | MetalPuffer | How the benchmark handles it |
|---|---|---|---|
| Counting frames as steps (frameskip 3) | counts agent decisions (`src/pufferl.cu:3092`) | counts agent decisions | Report agent steps/s. Report frames/s separately as 3× steps/s for both. |
| Counting replayed samples as new steps | not counted | not counted (trained SPS counts learner samples) | Report optimizer samples/s separately from new steps/s. |
| Self-play counting both seats | n/a for Breakout | Duel Arena reports both seats; learner samples/s is half | Breakout is single-agent. |
| Windowed or peak SPS | the dashboard shows a ≥0.6 s window rate (`src/pufferl.cu:3144-3150`) | cumulative average over the run (`src/ppo.mm:2199-2205`) | Report the steady log window, the budget divided by the launch-to-exit time and each engine’s own figure. |
| Excluding startup | clock starts after setup; CUDA-graph capture time is subtracted (`src/pufferl.cu:2085-2088`, `1258-1263`) | clock starts after setup, before iteration 0 (`src/ppo.mm:2042`), including shader compiles on first use | Report steady state, cold start where recoverable and time outside the engine clock. Neither log separates compile time. |
| Async overlap | default on, one epoch stale | off by default | Async off in Track A. In Track B, async is allowed and reported, with its learning effect. |
| Smaller or easier env | the CUDA env skips obs slots 8 and 9 (negligible work) | the built-in Breakout is a smaller task | Only the port is compared with PufferLib Breakout. |
| Faster path not available for the matched network | n/a | FlashPPO and the CPU share need an MLP; MinGRU runs the unfused path (`src/metal_ctx.hpp:1612-1622`) | Track A uses MinGRU on both. MLP numbers are never compared with PufferLib MinGRU numbers. |
| More optimizer work per step | replay 1.5 in the shipped config | 2 epochs by default | Track A sets replay 1 on both; Track B reports the work actually done. |
| Dropped tail of the budget | 80,832 steps never collected (floor) | ceil would add a rollout | Both run exactly 419 rollouts in Track A. Other arms round down to their own rollout size. |
| Eval time | excluded (`src/pufferl.cu:3193`) | separate command | Excluded from training time; end-to-end time also reported. |
| Best-of-N reporting | n/a | earlier results report the median of 3 runs | Every run is recorded; medians and intervals over all of them. |

## 4. Unconfirmed

- Bitwise run-to-run reproducibility of PufferLib training: no atomics were found, but cuBLAS kernel choice was not tested.
- Whether MetalPuffer's MinGRU path trains bit-reproducibly run to run: not yet tested.
