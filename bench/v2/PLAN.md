# MetalPuffer v2 on the M4: Implementation Plan

Written on 2026-12-17, before any v2 run. Tasks are worked in order; a step is ticked when its command gave the
expected output.

**Goal:** Remove the learning stall of MetalPuffer on the matched Breakout workload (training return 6.77), then
raise its speed on that workload as far as the M4 measurably allows, then choose M4-native defaults.

**Architecture:** Every new behaviour is a flag whose default leaves today's engine unchanged, so the frozen v1
results stay valid. Learning changes (Phase 1) live in the general PPO path: the GAE kernel, the loss kernel, a
per-minibatch advantage kernel and a Muon optimizer, each checked against an fp64 host reference in a new
`--test-algo` mode. Speed work (Phase 2) starts from a per-kernel GPU profile and keeps a change only if it is
faster end to end and learns the same.

**Tech Stack:** Objective-C++ and Metal Shading Language (`src/`, `shaders/`), Python 3 for the run scripts
(`bench/v2/`), the cross-platform benchmark's independent evaluator (`bench/cross-platform/eval/`).

**Spec:** the owner's brief of 2026-12-17, "Close the PufferLib Learning Gap and Max Out M4 Silicon". Its targets,
gates and guardrails are quoted below; this plan argues from them.

## Global Constraints

- Branch `perf/m4-maxout-v2`. Nothing under `bench/cross-platform/` that holds frozen v1 results is edited:
  `RESULTS.md`, `results/`, `runs/`, `BENCHMARK_PLAN.md`, `configs/`.
- **Default path unchanged in Phases 1 and 2.** With no new flag, a shortened Track A run saves the same weights,
  byte for byte, as the build at `dcb64d2` (`bench/v2/identity.sh`). Phase 3 adds a named preset; it does not
  change a default.
- **Phase order and gates (brief):** "Fix learning FIRST (Phase 1), then push locked-workload Metal throughput
  (Phase 2), then optimize M4-native defaults (Phase 3). Every phase must pass a multi-seed verification gate before
  moving on. No cherry-picked single runs."
- **No uber-kernel (brief):** env simulation, `simdgroup_matrix` products and GAE scans stay separate kernels.
- **Raw scores (brief):** "All reported scores MUST be true unclamped Breakout scores." Clamping happens only where
  the advantage kernel reads a reward. The reward buffer is never written by it.
- **The matched workload:** `--env-metal examples/puffer_breakout.metal --num-envs 4096 --bptt 32 --arch mingru
  --hidden 32 --layers 4 --minibatches 2 --epochs 1 --total-steps 54919168 --gamma 0.96761483 --gae-lambda
  0.982877254 --clip-coef 0.81228894 --vf-coef 3.46657705 --ent-coef 0.00489364704 --max-grad-norm 1.10759413`.
- **Seeds.** Development: 301–305 for each ablation row, 301–312 for a 12-seed check. Gate: 401–430. Final
  confirmatory (Phase 3): 101–130, never run on a v2 build before the configuration is locked.
- **Two scores, both raw.**
  - *Training return:* `ep_return` in the last line of the run's log, the mean score of the last 512 finished
    episodes. Every row reports it.
  - *Evaluator score:* the benchmark's evaluator on the final checkpoint, "final" protocol (1,024 episodes, seed
    900002, reference env on the CPU). Gates are judged on it.
- **A run fails** if any logged value is not finite, or if its training return ends below 20 (a stall).
- **Speed figures** carry the swap in use when they were measured. A figure from a Mac with swap in use or memory
  pressure not green is exploratory. Gate figures for Phases 2 and 3 are measured after a reboot on a quiet Mac.
- **Comparisons of two builds at the same seeds** are paired by seed (sign-flip permutation on per-seed
  differences, rounded to 9 decimals), with t and bootstrap intervals reported.
- Commits: one logical change each, zero compiler warnings, no co-author trailer. A change that lowers measured
  end-to-end speed or return is reverted and logged.
- Every run, its command, its commit and its result are kept in `bench/v2/results/<row>.json` by
  `bench/v2/ablate.py`, and `bench/v2/ABLATION_V2.md`'s table is generated from those files. No row is dropped. Raw
  logs and checkpoints stay in `bench/v2/runs/`, which git ignores.

## Where this plan departs from the brief, and why

The brief asks that its claims be checked against the code. These are the differences found in PufferLib 5.0 at
`64e4570` (`src/algo.cu`, `src/pufferl.cu`, `config/breakout.ini`):

| Brief | PufferLib's source | This plan |
|---|---|---|
| Muon momentum 0.95 | `breakout.ini`: 0.869982362 (0.95 is `default.ini`) | 0.869982362 |
| Newton–Schulz (3.4445, −4.7750, 2.0315) five times | Five different triples, `ns_coeffs` | PufferLib's five triples |
| Muon only on trunk matrices; heads and 1-D on AdamW | Muon on every 2-D weight, heads included; no 1-D weights exist | Both run as rows: `--muon-scope all` and `trunk` |
| Orthogonal init "matching PufferLib" | Uniform ±gain/√fan_in, encoder gain √2, others 1 | MetalPuffer is already orthogonal (√2, 0.01, 1). Row: `--init uniform` |
| Re-run values, then a T = 32 GAE scan | No extra pass: the minibatch's own training forward gives the values; the last step's advantage is 0 | PufferLib's rule, no extra pass |
| bf16 storage halves activation memory | MetalPuffer already stores activations and the weight copy in 16-bit floats | Measure first (Phase 2) |
| One encoder and double buffering remove stalls | Phase 9 measured the GPU busy 100–103% of wall time | Measure encoder overhead first (Phase 2) |

The speed band (10–14M steps/s) and the solve time (under 3.0 s) are the brief's targets. The log reports what is
measured, including a miss.

## Review Focus

- A new flag set on a path that does not implement it (FlashPPO at hidden 64 × 1 layer, the CPU share, `--eval`,
  behaviour cloning): the engine must refuse with a message, not ignore the flag. Test: Task 1.
- `--clamp-rewards` with an env whose episode return is summed from the reward buffer: the logged return must
  still be raw. Test: Task 1 (`algo_gae_clamp` checks the buffer is untouched).
- `--gae-recompute` with one minibatch per epoch (the contiguous path) and with several epochs. Test: Task 3.
- Muon on a 1 × H matrix (the critic head) and on a matrix with padded zero columns (the encoder). Test: Task 4.
- A non-finite gradient under Muon: the step must not write NaN into every weight silently; the run's NaN counter
  must report it. Test: Task 4.

---

## Phase 1: the learning ablation

### Task 0: Run scripts, baseline and identity check

**Files:**
- Create: `bench/v2/ablate.py`, `bench/v2/identity.sh`, `bench/v2/tests/test_ablate.py`, `bench/v2/ABLATION_V2.md`

**Interfaces:**
- Produces: `python3 bench/v2/ablate.py run --row NAME --seeds 301-305 [--save] -- <extra engine flags>` runs the
  matched workload plus the extra flags once per seed, writes `bench/v2/runs/<row>/s<seed>/{train.jsonl,stdout.log}`
  and adds one record per seed to `bench/v2/results/<row>.json`. `ablate.py table` rewrites the generated table in
  `ABLATION_V2.md` from every results file. `ablate.py score --row NAME` runs the evaluator on each saved final
  checkpoint.
- A record's fields: `seed`, `commit`, `dirty`, `binary_sha256`, `steps`, `train_return`, `peak_return`, `sps`,
  `wall_s`, `nonfinite` (bool), `stalled` (bool), `swap_used_mb`, `eval_score` (after `score`). The file also holds
  `row` and `flags`.

- [ ] **Step 1:** Write `test_ablate.py`: `summarise()` of a three-line log returns the last line's `ep_return` as
  `train_return`; a log with `nan` in any field gives `nonfinite: True`; `train_return < 20` gives `stalled: True`;
  `parse_seeds("301-305")` is `[301, 302, 303, 304, 305]`.
- [ ] **Step 2:** Run `python3 -m unittest bench/v2/tests/test_ablate.py`. Expected: FAIL (no module).
- [ ] **Step 3:** Implement `ablate.py`.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** `identity.sh`: saves weights of the matched workload at `--total-steps 2621440 --seed 101` from
  the current build and prints their SHA-256. Record the baseline value at `dcb64d2` in the script.
- [ ] **Step 6:** Rows `A0-baseline` (seeds 301–305), `D-lr-0.01` and `D-lr-0.03` (the unchanged engine with
  `--lr`). Commit scripts, log and table.

### Task 1 (brief 1A): reward clamping and the value-clip range

**Files:**
- Modify: `shaders/common.h` (`GaeParams`, `PpoLossParams`), `shaders/ppo.metal` (`gae_compute`, the value loss),
  `src/metal_ctx.hpp` (`EngineConfig`), `src/main.mm`, `src/ppo.mm`
- Create: `src/tests_algo.mm`; Modify: `Makefile`

**Interfaces:**
- Produces: `EngineConfig::clamp_rewards` (`--clamp-rewards`, default false); `EngineConfig::vf_clip_coef`
  (`--vf-clip-coef <float>`, default 0 = use `--clip-coef`); `GaeParams::clamp_rewards` (uint32);
  `PpoLossParams::vf_clip_coef` (float, in the slot of `pad_kl`); `int mp::run_algo_tests(const MetalCtx&)` behind
  `--test-algo`; `bool mp::v2_flags_supported(const EngineConfig&, std::string* why)`.

- [ ] **Step 1:** Tests in `tests_algo.mm`:
  - `algo_gae_clamp`: T = 8, B = 64, rewards uniform in [−8, 8]. With the flag, advantages equal an fp64 GAE of the
    clamped rewards within 1e-5, and the reward buffer is bit-identical afterwards. Without it, they equal the GAE
    of the raw rewards.
  - `algo_vf_clip`: for old value 0, target 10 and predictions {0.5, 2, 6}, the value gradient with
    `vf_clip_coef` 4.98 is `vf_coef × (pred − 10)` for all three; with 0 and `clip_coef` 0.81 it is 0 for 2 and 6.
  - `algo_flags_refused`: `v2_flags_supported` is false for hidden 64 × 1 layer MLP with `clamp_rewards`.
- [ ] **Step 2:** `make && ./metalpuffer --test-algo`. Expected: FAIL (unknown mode, then the assertions).
- [ ] **Step 3:** Implement. The fused FlashPPO path is skipped when a v2 flag is set and the general path can
  serve the network; otherwise the engine exits with `why`.
- [ ] **Step 4:** `--test-algo`, `--test-grad`, `--test-env`, `identity.sh`. Expected: all pass, identity equal.
- [ ] **Step 5:** Commit. Rows `A1a-clamp`, `A1b-clamp-vfclip4.98`, `A1c-clamp-vfunclipped` (`--vf-clip-coef
  1e30`).

### Task 2 (brief 1B): initialization and cell audit

**Files:** Modify: `src/network.mm`, `src/metal_ctx.hpp`, `src/main.mm`, `src/tests_algo.mm`

**Interfaces:**
- Produces: `EngineConfig::init_mode` (`--init orthogonal|uniform`, default orthogonal). `uniform` is PufferLib's
  rule: U(±gain/√fan_in), encoder gain √2, every other matrix 1, biases 0.

- [ ] **Step 1:** Tests: `algo_init_orthogonal` (each matrix's rows or columns are orthogonal with norm = gain,
  within 1e-4; biases are 0 except the highway's −1), `algo_init_uniform` (every weight within ±gain/√fan_in,
  sample variance within 10% of bound²/3).
- [ ] **Step 2:** Run. Expected: `algo_init_uniform` fails; `algo_init_orthogonal` shows whether a variance or
  fan-in bug exists.
- [ ] **Step 3:** Implement `--init uniform`; fix only what the orthogonal test shows to be wrong.
- [ ] **Step 4:** All test modes and `identity.sh`.
- [ ] **Step 5:** Commit. Row `A2-init-uniform` on the best row so far. The cell's candidate function (tanh
  against PufferLib's piecewise form) is changed only if Phase 1 misses its gate with everything else matched,
  because it touches every MinGRU kernel and the evaluator.

### Task 3 (brief 1C): advantages from the current network

**Files:** Modify: `shaders/ppo.metal` (new `gae_minibatch`), `src/ppo.mm`, `src/metal_ctx.hpp`, `src/main.mm`,
`src/tests_algo.mm`

**Interfaces:**
- Produces: `EngineConfig::gae_recompute` (`--gae-recompute`). After a minibatch's training forward, `gae_minibatch`
  writes that minibatch's advantages and returns from the forward's own values; the last step of the horizon gets
  advantage 0 and return = value (PufferLib, `puff_advantage`). The advantage statistics run after it.

- [ ] **Step 1:** Test `algo_gae_minibatch`: T = 8, B = 64, a permutation, MB = 32; the kernel's output for
  minibatch 1 equals an fp64 scan over the permuted columns within 1e-5; the last step's advantage is exactly 0.
- [ ] **Step 2:** Run. Expected: FAIL (no kernel).
- [ ] **Step 3:** Implement; the contiguous (one-minibatch) path uses the minibatch buffers when the flag is set.
- [ ] **Step 4:** All test modes and `identity.sh`.
- [ ] **Step 5:** Commit. Row `A3-gae-recompute`.

### Task 4 (brief 1D): Muon, the cosine schedule, raw advantages

**Files:** Create: `shaders/opt.metal`, `src/muon.hpp`; Modify: `src/metal_ctx.hpp` (shader list, config),
`src/main.mm`, `src/ppo.mm`, `src/network.mm` (matrix table), `src/tests_algo.mm`, `Makefile`

**Interfaces:**
- Produces: `--opt adamw|muon` (default adamw); `--muon-scope all|trunk` (default all); `--muon-lr <float>`;
  `--muon-momentum <float>` (default 0.95); `--lr-schedule linear|cosine` (default linear, today's 2% floor);
  `--min-lr-ratio <float>` (cosine only, default 0); `--no-adv-norm`.
- `float mp::scheduled_lr(float base, LrSchedule s, float min_ratio, uint32_t it, uint32_t total)`.
- Muon, as PufferLib's `muon_step`: global L2 clip by `--max-grad-norm` (eps 1e-6); Nesterov momentum buffer
  `m = μm + g`, update `u = g + μm`; for each 2-D weight in scope, Frobenius normalise (floor 1e-7), five
  Newton–Schulz steps `X ← (aI + bA + cA²)X` with `A = XXᵀ` (or the transposed form when rows > columns) and
  PufferLib's five triples, final scale √max(1, rows/columns); `w ← w − lr·u`. Everything else stays on AdamW at
  `--lr`.

- [ ] **Step 1:** Tests: `algo_cosine_lr` (it = 0 gives base; it = total/2 gives base/2; the last gives
  base·0.5·(1 + cos(π(total−1)/total)); linear is unchanged); `algo_muon_step` (matrices 96×32, 32×120 with two
  zero columns, 3×32, 1×32, random gradients, two steps: weights equal an fp64 host Muon within 1e-4 relative;
  out-of-scope weights equal the AdamW kernel's result bitwise); `algo_muon_nonfinite` (a NaN gradient sets the
  metrics' non-finite flag).
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement, simplest correct kernels first (one dispatch per Newton–Schulz product).
- [ ] **Step 4:** All test modes and `identity.sh`.
- [ ] **Step 5:** Commit. Rows `A4a-muon-all` (`--opt muon --muon-scope all --muon-lr 0.0627130643
  --muon-momentum 0.869982362 --lr-schedule cosine --no-adv-norm`), `A4b-muon-trunk`, `A4c-muon-all-advnorm`.

### Task 5: Attribution and the Phase 1 gate

- [ ] **Step 1:** Leave-one-out rows from the best row: each PufferLib rule removed alone (5 seeds each).
- [ ] **Step 2:** The best row at seeds 301–312 with `--save`; `ablate.py score`.
- [ ] **Step 3:** The same row at gate seeds 401–430 with `--save`; `ablate.py score`.
- [ ] **Step 4:** `python3 bench/v2/ablate.py gate phase1 --row <row>` prints `PHASE 1 GATE: PASS` when, over
  seeds 401–430: 30 runs, none non-finite, none stalled, mean evaluator score ≥ 700. Otherwise `FAIL` and why.
- [ ] **Step 5:** Commit the table and the gate's output. If the gate fails, the log says so and Phase 2 does not
  start.

## Phase 2: speed on the locked workload (detailed after Phase 1's gate)

Target (brief): end-to-end speed from 5.56M "into the 10M–14M+ steps/s band" without degrading Phase 1's learning
("p > 0.1 two-sided check against Phase 1 returns across 12 seeds"). Order, each step measured before the next:

1. Per-kernel GPU profile of the Phase 1 winner (`MP_PROFILE_KERNELS`), and a roofline: memory traffic and FLOPs
   per iteration against measured bandwidth and measured GEMM rates.
2. Storage precision: check what Metal's 16-bit types give on the measured shapes (the engine already uses fp16).
3. Fused rollout inference (policy step + sampling in threadgroup memory); benchmark against the current kernels.
4. Fused training forward/loss/backward tiles; benchmark against the current kernels and MPS; fp64 gradient check.
5. Encoder and command-buffer structure, only if step 1 shows time outside kernels.

Gate (brief): gradient check within tolerance; a 30-run locked benchmark with evaluator mean ≥ 700 and the
end-to-end speed, measured after a reboot on a quiet Mac.

### Phase 2 in detail

Written on 2026-12-18, after Phase 1's gate, after steps 1 and 3, and after the first check of step 4's forward
kernel found values that differ from the unfused kernels by one half-float step. No learning or speed result for
step 4 existed when the rules below were set.

**Where the time goes.** Phase 1's flags with `--fused-rollout`, `MP_PROFILE_KERNELS`, exploratory (swap in use):
21.2 ms of GPU time per iteration of 131,072 steps.

| Part | Kernels (ms per iteration) | Sum |
|---|---|---|
| Training backward | bwd_scan 3.86, bwd_dx 2.88, bwd_dw 2.07, bwd_enc 0.72 | 9.5 |
| Training forward | fwd_scan 2.17, fwd_gemm 2.06, fwd_in 0.83 | 5.1 |
| Rollout | roll_body 2.21, roll_heads 1.08, env_step 0.58 | 3.9 |
| Heads, loss, optimizer, gather | mb_gather 0.81, muon 0.68, fwd_heads 0.56, bwd_heads 0.48, ppo_loss 0.11, GAE 0.09 | 2.7 |

**Order of step 4.** 4a: the training forward as one dispatch. 4b: the training backward (scan, input gradient,
weight gradient). 4c: whatever a new profile shows next. Each is a flag, off by default.

**A step is kept only if all of these hold.**

1. The default path is unchanged: `bash bench/v2/identity.sh` prints `IDENTITY: PASS`.
2. It computes the same thing, shown one of two ways:
   - *Same bits.* Its check in `./metalpuffer --test-algo` finds no differing value, and a full matched run saves
     the same checkpoint with and without the flag. The learning is then the same by construction.
   - *Not the same bits.* Its check bounds the difference (bit-identical wherever inputs and order of arithmetic
     are the same; at most one half-float step at the first point of difference), `./metalpuffer --test-grad`
     passes with the flag on, and the learning check passes: seeds 301–312 with and without the flag, saved and
     scored, and `python3 bench/v2/ablate.py compare --base … --option … --learning-check` prints
     `LEARNING CHECK: PASS` (the brief's rule: no difference detected at two-sided p > 0.1 over 12 paired seeds).
     The comparison's intervals are reported with the verdict, because 12 seeds cannot show that a small
     difference is absent.
3. It is faster end to end: an interleaved comparison (`bench/v2/pair.sh`, at least 6 seeds) whose paired
   interval lies above zero. A step that is not faster is reverted and logged.

A speed reading taken with swap in use, or beside another heavy job, is exploratory and is labelled so. It decides
what to try next, not what is reported.

**Step 4b's check, written on 2026-12-18 before its kernel existed.** The fused backward cannot give the same bits,
for two reasons known in advance. A layer's weight and bias gradients are sums over every row of the minibatch, and
the fused kernel adds the rows in a different order (inside each threadgroup, then across threadgroups). And its
scan over time treats each step as an affine map of the carried gradient and combines the maps in parallel, where
the unfused kernel applies them one after another. So it takes the "not the same bits" route of rule 2, with the
check made concrete here, at 8, 16, 32 and 64 steps per sequence and 37 sequences:

1. On a one-layer network, where the fused kernel reads exactly what the unfused kernels read, every gate gradient
   (the first point of difference) is within one half-float step of the unfused kernels' value.
2. On the four-layer network, each gradient the backward pass produces (every layer's weights and biases, the
   encoder's, the gradient handed to the encoder, the initial-state gradient) differs from the unfused kernels' by
   at most 1e-3 of that tensor's largest magnitude. This bound is an addition to rule 2: "one half-float step"
   speaks of values stored as halves, and the weight gradients are fp32 sums whose order changes. The measured
   differences are reported with the result, whatever they are.
3. `./metalpuffer --test-grad` gains rows that run the fused forward and backward against the fp64 reference, at
   the threshold its other 16-bit rows use (5e-3).

Then the learning check and the interleaved speed comparison, as rules 2 and 3 say.

**What the first runs showed, and an amendment made and withdrawn (2026-12-18).** The first run met check 1
(28 of 426,240 gate gradients differ, none by more than one half-float step) and failed check 2 for one tensor, the
gradient handed to the encoder: 1.29e-3, 1.48e-3 and 1.47e-3 of its largest magnitude at 8, 16 and 32 steps per
sequence. I read that as a bound set too tight for a tensor stored as halves and amended it to one half-float step
per layer (commit 02a41c6). That reading was wrong and the amendment is withdrawn: the bound had caught a defect.

The kernel kept the highway's share of the input gradient in a register, and fast math dropped its rounding to
half, a rounding the unfused kernels perform when they store that value. A quarter of each layer's outputs then
differed by one half-float step, and the differences grew through the layers. With the rounding kept, a layer's
output differs from the unfused kernels' in 0, 5, 13 and 5 values (of 9,472 to 75,776, at 8, 16, 32 and 64 steps);
it was a quarter of them. The same look found the bias gradient summing gate gradients after their rounding to
half, where the unfused scan sums them before it; that is corrected too.

Check 2 stands as first written: 1e-3 of the largest magnitude, for every tensor. With both corrections the worst
tensor is the gradient handed to the encoder, at 4.9e-4. No gradient-test, learning or speed result existed when the
amendment was made or when it was withdrawn.

**The gate, run once on the final flags.** After a reboot, with swap at 0 MB, memory pressure green and no other
heavy job: seeds 401–430, saved and scored. It passes if no run fails and the evaluator mean is at least 700; the
median steps/s of the 30 runs is Phase 2's speed. Reported with it: the paired comparison with `P1-gate` on the
evaluator score (the same seeds), the time to a training return of 700, and the machine's state as recorded for
the `Q1-quiet` rows.

## Phase 3: M4-native defaults (detailed after Phase 2's gate)

Sweep batch shapes (1,024×32, 2,048×32, 2,048×16, 4,096×16), epochs {1, 2, 3}, minibatches {1, 2, 4} and the
learning rate on development seeds; choose on the frontier of (time to 800, final score, wall time for 55M steps);
lock; then run seeds 101–130 once. The table compares frozen v1, v2 and PufferLib's 30-run arms: speed, final
score, time to 700, and speed per GB/s of published memory bandwidth (a calculated normalisation, labelled so).
