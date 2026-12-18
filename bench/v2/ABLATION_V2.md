# MetalPuffer v2 on the M4: ablation and speed log

The plan is `bench/v2/PLAN.md`, written before any run here. This file records every run of that plan.

- **Workload.** The matched Breakout workload of the cross-platform benchmark's Track A: a MinGRU of hidden size 32
  and 4 layers, 4,096 envs × 32 steps, 2 minibatches, 1 epoch, 54,919,168 agent steps, PufferLib's Breakout
  discount, clip and loss weights. Each row adds the flags it names.
- **Scores are raw Breakout scores** (maximum 864). The training return is the mean score of the last 512 episodes
  that finished in training. The evaluator score is the benchmark's independent evaluator on the final checkpoint:
  1,024 episodes in the reference env on the CPU.
- **Seeds.** Development rows use 301–305; a 12-seed check uses 301–312; gates use 401–430.
- **Speed.** Steps/s is the whole run's agent steps over its wall time, as the engine logs it. The swap column says
  how much swap the Mac had in use: with swap in use a speed figure is exploratory.
- **Records.** One file per row in `bench/v2/results/`, with each run's seed, commit, binary and shader hashes and
  figures. The table below is generated from them by `python3 bench/v2/ablate.py table`. A row's flags never change
  and no run is replaced.

## Every row

<!-- table:begin -->
| Row | Extra flags | Seeds | Training return: mean (range) | Evaluator score: mean (scored) | Steps/s: median | Swap in use | Failures | Commit |
|---|---|---|---|---|---|---|---|---|
| A0-baseline | none | 5 (301–305) | 6.7 (6.4–7.0) | not scored | 5.72M | 4653–4669 MB | 5 stalled | e6a5dd7 |
| A1a-clamp-lr0.03 | `--clamp-rewards --lr 0.03` | 5 (301–305) | 69.9 (28.5–117.1) | not scored | 5.62M | 4445–4477 MB | none | 000c693 |
| A1a-clamp | `--clamp-rewards` | 5 (301–305) | 6.7 (6.6–6.8) | not scored | 5.66M | 4637–4637 MB | 5 stalled | 000c693 |
| A1b-clamp-vfclip4.98-lr0.03 | `--clamp-rewards --vf-clip-coef 4.97819614 --lr 0.03` | 5 (301–305) | 65.6 (49.3–82.4) | not scored | 5.69M | 4429–4445 MB | none | 000c693 |
| A1b-clamp-vfclip4.98 | `--clamp-rewards --vf-clip-coef 4.97819614` | 5 (301–305) | 6.7 (6.6–6.8) | not scored | 5.64M | 4621–4637 MB | 5 stalled | 000c693 |
| A1c-clamp-vfunclipped-lr0.03 | `--clamp-rewards --vf-clip-coef 1e30 --lr 0.03` | 5 (301–305) | 65.6 (49.3–82.5) | not scored | 5.66M | 4421–4429 MB | none | 000c693 |
| A1c-clamp-vfunclipped | `--clamp-rewards --vf-clip-coef 1e30` | 5 (301–305) | 6.7 (6.6–6.8) | not scored | 5.70M | 4589–4621 MB | 5 stalled | 000c693 |
| A2-init-uniform-lr0.03 | `--clamp-rewards --vf-clip-coef 4.97819614 --init uniform --lr 0.03` | 5 (301–305) | 42.2 (21.2–71.1) | not scored | 5.62M | 4413–4413 MB | none | bc9a527 |
| A2-init-uniform | `--clamp-rewards --vf-clip-coef 4.97819614 --init uniform` | 5 (301–305) | 5.3 (4.6–6.9) | not scored | 5.67M | 4413–4413 MB | 5 stalled | bc9a527 |
| A3-gae-recompute-lr0.03 | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --lr 0.03` | 5 (301–305) | 74.5 (31.8–187.0) | not scored | 5.65M | 4413–4413 MB | none | 5fc0c43 |
| A3-gae-recompute | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute` | 5 (301–305) | 6.8 (6.7–6.9) | not scored | 5.65M | 4413–4413 MB | 5 stalled | 5fc0c43 |
| A4a-muon-all | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --muon-momentum 0.869982362 --lr-schedule cosine --no-adv-norm` | 5 (301–305) | 699.9 (625.5–785.6) | not scored | 5.45M | 3769–3769 MB | none | 40eeeb6 |
| A4b-muon-trunk | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --muon-momentum 0.869982362 --lr-schedule cosine --muon-scope trunk --no-adv-norm` | 5 (301–305) | 682.0 (612.0–747.7) | not scored | 5.55M | 3769–3769 MB | none | 40eeeb6 |
| A4c-muon-all-advnorm | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --muon-momentum 0.869982362 --lr-schedule cosine` | 5 (301–305) | 417.9 (303.2–496.2) | not scored | 5.48M | 3769–3769 MB | none | 40eeeb6 |
| C12-muon-all | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --muon-momentum 0.869982362 --lr-schedule cosine --no-adv-norm` | 12 (301–312) | 705.2 (517.0–814.7) | 747.0 (12 of 12) | 5.43M | 3761–3769 MB | none | 40eeeb6 |
| C12-winner | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --muon-momentum 0.869982362 --lr-schedule cosine --no-adv-norm --lr 0.1` | 12 (301–312) | 802.6 (739.4–855.1) | 800.0 (12 of 12) | 5.34M | 3505–3513 MB | none | 40eeeb6 |
| D-lr-0.01 | `--lr 0.01` | 5 (301–305) | 33.8 (6.2–86.5) | not scored | 5.64M | 4645–4653 MB | 3 stalled | e6a5dd7 |
| D-lr-0.03 | `--lr 0.03` | 5 (301–305) | 86.8 (29.1–120.8) | not scored | 5.69M | 4645–4645 MB | none | e6a5dd7 |
| D-lr-0.1 | `--lr 0.1` | 5 (301–305) | 16.7 (3.4–33.3) | not scored | 5.65M | 4645–4645 MB | 3 non-finite, 3 stalled, 3 stopped early | e6a5dd7 |
| L1-no-clamp | `--vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --muon-momentum 0.869982362 --lr-schedule cosine --no-adv-norm` | 5 (301–305) | 297.0 (250.4–324.3) | not scored | 5.42M | 3769–3769 MB | none | 40eeeb6 |
| L2-no-vfclip | `--clamp-rewards --gae-recompute --opt muon --muon-lr 0.0627130643 --muon-momentum 0.869982362 --lr-schedule cosine --no-adv-norm` | 5 (301–305) | 676.7 (601.6–764.2) | not scored | 5.43M | 3769–3769 MB | none | 40eeeb6 |
| L3-no-gae-recompute | `--clamp-rewards --vf-clip-coef 4.97819614 --opt muon --muon-lr 0.0627130643 --muon-momentum 0.869982362 --lr-schedule cosine --no-adv-norm` | 5 (301–305) | 615.7 (410.3–781.0) | not scored | 5.43M | 3769–3769 MB | none | 40eeeb6 |
| L4-linear-schedule | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --muon-momentum 0.869982362 --no-adv-norm` | 5 (301–305) | 601.8 (429.3–707.8) | not scored | 5.42M | 3769–3769 MB | none | 40eeeb6 |
| L4b-base | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --muon-momentum 0.869982362 --lr-schedule cosine --no-adv-norm --lr 0.1 --fused-rollout --fused-train-fwd` | 12 (301–312) | 802.5 (739.4–855.1) | 800.0 (12 of 12) | 6.55M | 0–0 MB | none | 6bf1fb6 |
| L4b-fused-bwd | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --muon-momentum 0.869982362 --lr-schedule cosine --no-adv-norm --lr 0.1 --fused-rollout --fused-train-fwd --fused-train-bwd` | 12 (301–312) | 819.8 (763.3–840.8) | 805.2 (12 of 12) | 6.83M | 0–0 MB | none | 6bf1fb6 |
| L6-adamw-lr0.03 | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --lr 0.03 --lr-schedule cosine --no-adv-norm` | 5 (301–305) | 91.6 (49.3–145.6) | not scored | 5.63M | 3769–3769 MB | none | 40eeeb6 |
| P1-gate | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --muon-momentum 0.869982362 --lr-schedule cosine --no-adv-norm --lr 0.1` | 30 (401–430) | 800.6 (727.2–851.4) | 798.9 (30 of 30) | 5.52M | 3497–3505 MB | none | 0ea03da |
| Q1-quiet-base | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --muon-momentum 0.869982362 --lr-schedule cosine --no-adv-norm --lr 0.1` | 6 (301–306) | 823.1 (788.9–839.2) | not scored | 5.47M | 0–0 MB | none | 9f14d27 |
| Q1-quiet-fused-rollout | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --muon-momentum 0.869982362 --lr-schedule cosine --no-adv-norm --lr 0.1 --fused-rollout` | 6 (301–306) | 823.1 (788.9–839.2) | not scored | 6.16M | 0–0 MB | none | 9f14d27 |
| S4a-fused-rollout | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --muon-momentum 0.869982362 --lr-schedule cosine --no-adv-norm --lr 0.1 --fused-rollout` | 6 (301–306) | 821.5 (787.2–835.9) | not scored | 5.72M | 0–0 MB | none | 046d2cc |
| S4a-fused-train-fwd | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --muon-momentum 0.869982362 --lr-schedule cosine --no-adv-norm --lr 0.1 --fused-rollout --fused-train-fwd` | 6 (301–306) | 822.6 (788.9–839.2) | not scored | 6.03M | 0–0 MB | none | 046d2cc |
| S4a2-fused-rollout | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --muon-momentum 0.869982362 --lr-schedule cosine --no-adv-norm --lr 0.1 --fused-rollout` | 6 (301–306) | 822.8 (788.9–839.2) | not scored | 5.95M | 0–0 MB | none | 4d2a1f4 |
| S4a2-fused-train-fwd | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --muon-momentum 0.869982362 --lr-schedule cosine --no-adv-norm --lr 0.1 --fused-rollout --fused-train-fwd` | 6 (301–306) | 823.1 (788.9–839.2) | not scored | 6.27M | 0–0 MB | none | 4d2a1f4 |
| S4c-base | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --muon-momentum 0.869982362 --lr-schedule cosine --no-adv-norm --lr 0.1 --fused-rollout --fused-train-fwd --fused-train-bwd` | 6 (301–306) | 815.9 (763.5–840.8) | not scored | 6.95M | 0–0 MB | none | 191e8c2 |
| S4c-fused-gather | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --muon-momentum 0.869982362 --lr-schedule cosine --no-adv-norm --lr 0.1 --fused-rollout --fused-train-fwd --fused-train-bwd --fused-gather` | 6 (301–306) | 815.9 (760.3–840.8) | not scored | 7.05M | 0–0 MB | none | 191e8c2 |
| V1-init-uniform | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --lr-schedule cosine --no-adv-norm --muon-momentum 0.869982362 --init uniform` | 5 (301–305) | 684.9 (592.9–807.3) | not scored | 1.69M | 3553–3553 MB | none | 40eeeb6 |
| V2-momentum-0.95 | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --lr-schedule cosine --no-adv-norm --muon-momentum 0.95` | 5 (301–305) | 757.9 (677.8–819.1) | not scored | 5.46M | 3529–3545 MB | none | 40eeeb6 |
| V3-bias-lr-0.03 | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --lr-schedule cosine --no-adv-norm --muon-momentum 0.869982362 --lr 0.03` | 5 (301–305) | 791.4 (677.4–840.1) | not scored | 5.44M | 3529–3529 MB | none | 40eeeb6 |
| V4-bias-lr-0.0003 | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --lr-schedule cosine --no-adv-norm --muon-momentum 0.869982362 --lr 0.0003` | 5 (301–305) | 733.7 (630.7–783.0) | not scored | 5.48M | 3529–3529 MB | none | 40eeeb6 |
| V5-momentum-0.95-bias-lr-0.03 | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --lr-schedule cosine --no-adv-norm --muon-momentum 0.95 --lr 0.03` | 5 (301–305) | 730.1 (595.7–819.1) | not scored | 5.42M | 3521–3529 MB | none | 40eeeb6 |
| V6-bias-lr-0.1 | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --lr-schedule cosine --no-adv-norm --muon-momentum 0.869982362 --lr 0.1` | 5 (301–305) | 823.4 (788.9–839.2) | not scored | 5.35M | 3521–3521 MB | none | 40eeeb6 |
| V7-momentum-0.95-bias-lr-0.1 | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --lr-schedule cosine --no-adv-norm --muon-momentum 0.95 --lr 0.1` | 5 (301–305) | 809.8 (791.7–839.4) | not scored | 5.21M | 3521–3521 MB | none | 40eeeb6 |
| V8-bias-lr-0.3 | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --muon-momentum 0.869982362 --lr-schedule cosine --no-adv-norm --lr 0.3` | 5 (301–305) | 718.9 (616.1–828.7) | not scored | 5.55M | 3521–3521 MB | none | 40eeeb6 |
| V9-bias-lr-0.06 | `--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643 --muon-momentum 0.869982362 --lr-schedule cosine --no-adv-norm --lr 0.0627130643` | 5 (301–305) | 794.5 (750.5–811.4) | not scored | 5.53M | 3513–3521 MB | none | 40eeeb6 |
<!-- table:end -->

## Phase 1: the learning ablation

**Gate: passed.** `python3 bench/v2/ablate.py gate phase1 --row P1-gate` prints
`PHASE 1 GATE: PASS: mean evaluator score 798.9 over 30 seeds (needs 700)`.

| On the matched workload | Frozen v1 engine (row A0) | v2 (row P1-gate, seeds 401–430) |
|---|---|---|
| Evaluator score, final checkpoint | not scored (training stalled) | **798.9** mean; 720.0–851.3; SD 32.7; 95% t interval 786.7–811.1 |
| Training return at the end | 6.7 mean (5 seeds, all stalled) | 800.6 mean; 727.2–851.4 |
| Runs that stalled or went non-finite | 5 of 5 stalled | 0 of 30 |
| Time until the training return first reached 700 | never | median 9.27 s (8.54–9.98 s), at a median 50.6M steps |
| Steps/s, whole run (exploratory) | 5.72M median | 5.52M median |

All figures are measured. Scores are raw Breakout scores; 864 is the maximum. The gate's flags:

```
--clamp-rewards --vf-clip-coef 4.97819614 --gae-recompute --opt muon --muon-lr 0.0627130643
--muon-momentum 0.869982362 --lr-schedule cosine --no-adv-norm --lr 0.1
```

The configuration was chosen on development seeds 301–312 only. Seeds 401–430 ran once, after the choice, at commit
`0ea03da`.

### The brief's steps, added one at a time

Five development seeds per row (301–305). The second column of results repeats the row at an AdamW rate of 0.03,
because at the workload's own 0.003 every AdamW row stalls and hides the step's effect.

| Step | Row | What it adds | Training return, lr 0.003 | Training return, lr 0.03 |
|---|---|---|---|---|
| start | A0-baseline, D-lr-0.03 | nothing | 6.7 (5 stalled) | 86.8 |
| 1A | A1a-clamp | rewards clamped to ±1 where advantages read them | 6.7 (5 stalled) | 69.9 |
| 1A | A1b-clamp-vfclip4.98 | value clip widened from 0.81 to 4.98 | 6.7 (5 stalled) | 65.6 |
| 1A | A1c-clamp-vfunclipped | value loss unclipped instead | 6.7 (5 stalled) | 65.6 |
| 1B | A2-init-uniform | PufferLib's uniform init in place of orthogonal | 5.3 (5 stalled) | 42.2 |
| 1C | A3-gae-recompute | advantages from the training forward's own values | 6.8 (5 stalled) | 74.5 |
| 1D | A4a-muon-all | Muon at 0.0627 on every matrix, cosine schedule, no advantage normalisation | **699.9** | (Muon's own rate) |
| chosen | V6-bias-lr-0.1 | AdamW rate for the biases raised from 0.003 to 0.1 | **823.4** | |

Steps 1A to 1C change nothing by themselves: under AdamW the run stalls at 0.003 and reaches 42–87 at 0.03. The
optimizer is what was missing. `D-lr-0.1` shows AdamW cannot simply be run faster: 3 of 5 runs went non-finite.

### What each rule is worth once Muon is in

Each row removes one rule from `A4a-muon-all` (699.9). Differences are paired by seed, option minus A4a, on the
training return. With 5 seeds the smallest possible two-sided sign-flip p is 0.0625, so these rows rank the rules;
they do not prove the small ones.

| Row | Rule removed or changed | Training return | Paired difference | Sign-flip p |
|---|---|---|---|---|
| L6-adamw-lr0.03 | Muon (AdamW at 0.03, everything else kept) | 91.6 | −608.2 | 0.0625 |
| L1-no-clamp | reward clamp | 297.0 | −402.9 | 0.0625 |
| A4c-muon-all-advnorm | advantage normalisation put back | 417.9 | −282.0 | 0.0625 |
| L4-linear-schedule | cosine schedule (linear instead) | 601.8 | −98.1 | 0.125 |
| L3-no-gae-recompute | advantages from the training forward | 615.7 | −84.2 | 0.25 |
| L2-no-vfclip | wide value clip (0.81 instead) | 676.7 | −23.2 | 0.69 |
| A4b-muon-trunk | Muon on the heads (heads on AdamW instead) | 682.0 | −17.9 | 0.81 |
| V1-init-uniform | orthogonal init (uniform instead) | 684.9 | −14.9 | 0.63 |

Three rules carry the result, in this order: Muon, the reward clamp, and raw (unnormalised) advantages. The cosine
schedule and the per-minibatch advantages each look worth 80–100 points but 5 seeds do not settle them. The value
clip, the Muon scope and the init make no difference that 5 seeds can see.

### Variants tried on development seeds

| Row | Change from A4a | Training return | Paired difference | Sign-flip p |
|---|---|---|---|---|
| V2-momentum-0.95 | Muon momentum 0.95 (the brief's value) | 757.9 | +58.1 | 0.0625 |
| V4-bias-lr-0.0003 | bias rate 0.0003 | 733.7 | +33.9 | 0.44 |
| V3-bias-lr-0.03 | bias rate 0.03 | 791.4 | +91.5 | 0.0625 |
| V9-bias-lr-0.06 | bias rate 0.0627 (Muon's rate) | 794.5 | +94.7 | 0.0625 |
| **V6-bias-lr-0.1** | **bias rate 0.1** | **823.4** | **+123.5** | 0.0625 |
| V8-bias-lr-0.3 | bias rate 0.3 | 718.9 | +19.0 | 0.38 |
| V5-momentum-0.95-bias-lr-0.03 | momentum 0.95 and bias rate 0.03 | 730.1 | +30.2 | 0.56 |
| V7-momentum-0.95-bias-lr-0.1 | momentum 0.95 and bias rate 0.1 | 809.8 | +109.9 | 0.0625 |

- **The bias rate.** PufferLib's network has no biases; MetalPuffer's has, and under `--muon-scope all` they are
  the only parameters left on AdamW, at `--lr`. At the workload's 0.003 they barely move while Muon moves the
  matrices at 0.0627. The score rises with the bias rate up to 0.1 and falls at 0.3.
- **Momentum.** 0.95 helps at the low bias rate (+58.1) and does not at 0.1 (V7 against V6: −13.6, p = 0.5), so
  PufferLib's Breakout value, 0.87, stays.
- **Chosen:** V6's flags. They are a choice made on 5 seeds among 8 variants, so the 12-seed check and the gate
  below are what the result rests on.

### The 12-seed check and the gate

| Row | Seeds | Training return | Evaluator score | Range of evaluator scores |
|---|---|---|---|---|
| C12-muon-all (A4a's flags) | 301–312 | 705.2 | 747.0 | 638.1–835.1 |
| C12-winner (V6's flags) | 301–312 | 802.6 | 800.0 | 720.8–856.5 |
| **P1-gate (V6's flags)** | **401–430** | **800.6** | **798.9** | **720.0–851.3** |

- C12-winner against C12-muon-all, paired on the evaluator score: +53.0, sign-flip p = 0.0039, 95% t interval
  +21.2 to +84.8, bootstrap interval +27.6 to +81.8
  (`python3 bench/v2/ablate.py compare --base C12-muon-all --option C12-winner`).
- The gate's mean (798.9, fresh seeds) agrees with the development check (800.0), so the choice did not overfit
  the development seeds.
- The brief asked for 750 or more; the gate needed 700. The gate's mean is 798.9 and its lowest run is 720.0.

### Where Phase 1 departs from the brief

| The brief | What was done | Why |
|---|---|---|
| Muon momentum 0.95 | 0.869982362 | PufferLib's Breakout config. 0.95 was run (V2, V5, V7) and is not better at the chosen bias rate. |
| Newton–Schulz (3.4445, −4.7750, 2.0315), five times | PufferLib's five different triples | Read from `ns_coeffs` in PufferLib's source. |
| Muon only on the trunk; heads on AdamW | Muon on every matrix, heads included | It is what PufferLib does. Trunk-only was run (A4b): no difference seen. Biases stay on AdamW either way. |
| The policy and value heads as separate matrices | One (actions + 1) × hidden matrix | PufferLib has one decoder layer; orthogonalising the heads apart would be a different rule. |
| Orthogonal init "matching PufferLib" | Orthogonal kept (MetalPuffer's own) | PufferLib's init is uniform, not orthogonal. Uniform was run (A2, V1): no gain. |
| Re-run the values, then a GAE scan before each minibatch | No extra pass | PufferLib takes the values from the minibatch's own training forward; the last step's advantage is 0. |
| Muon step inside threadgroup memory | One threadgroup per matrix, scratch in device memory | The matrices are tiny; the optimizer is under 3% of the run (exploratory). Phase 2 measures it. |
| Bitwise-equal masked AdamW | Equal to 1.2e-07 | The optimizer library is compiled with safe math, the engine's kernels with fast math. |

### Notes on these measurements

- **Speeds are exploratory.** The Mac had 3.5–4.7 GB of swap in use for every row and was not rebooted. From
  `V1-init-uniform` on, the cross-platform benchmark's scoring ran beside the training runs on six CPU threads.
  Phase 2's figures are measured after a reboot on a quiet Mac.
- **Rows whose speed is an artefact.** The Mac slept during `V1-init-uniform` (its seed 305 shows 0.07M steps/s
  over 792 s) and its other four runs fought for the CPU (1.7–2.8M). Their returns are valid: training is
  deterministic and does not depend on wall time. Since then the run script holds off system sleep as well as
  idle sleep, measures any sleep during a run, and leaves a slept run out of its row's speed (the table says how
  many).
- **What Muon costs.** Muon rows ran at 5.34–5.55M steps/s (medians) against 5.62–5.72M for AdamW rows on the
  same, non-quiet machine: roughly 3% slower.
- **Determinism.** The same flags and seed give the same final checkpoint, byte for byte (seed 301: four runs,
  one hash). The logged training return does not repeat exactly: two such runs logged 718.04 and 718.14. Every
  logged loss is equal on all 419 lines; the episode statistics differ on 61 to 70 lines. The cause is not found
  yet. Evaluator scores come from the checkpoint and are not affected.
- **The default path is unchanged.** With none of the new flags the engine saves the same weights, byte for byte,
  as the frozen build: `bash bench/v2/identity.sh` prints `IDENTITY: PASS` after every engine change.

## Phase 2: speed on the locked workload

**Not finished.** The gate (30 runs of the final build on a quiet Mac after a reboot, with the learning check) has
not run. This section records each step as it is measured.

### Step 3: the rollout's policy body in one dispatch (`--fused-rollout`)

The rollout's policy step was 1 + 2 × layers dispatches of 4,096 rows each, and their cost was the dispatches, not
the arithmetic. One kernel (`shaders/fused.metal`) now runs the encoder and every MinGRU + highway layer for 64
envs per threadgroup, with the layer inputs in threadgroup memory.

- **Same arithmetic.** `./metalpuffer --test-algo` compares the kernel's output and recurrent state with the
  unfused kernels bit for bit (`fused_rollout`). In the six pairs below each seed ends at the same training return
  with and without the flag.
- **Speed, measured on a quiet Mac just after a reboot:**

| Row | Seeds | Steps/s, each run | Median | Swap in use |
|---|---|---|---|---|
| Q1-quiet-base (Phase 1's flags) | 301–306 | 5.485M, 5.445M, 5.469M, 5.467M, 5.465M, 5.469M | 5.47M | 0 MB |
| Q1-quiet-fused-rollout (adds `--fused-rollout`) | 301–306 | 6.191M, 6.138M, 6.140M, 6.157M, 6.161M, 6.165M | 6.16M | 0 MB |

- Paired by seed: +0.692M steps/s (+12.7%), 95% t interval +0.680M to +0.704M, bootstrap interval +0.681M to
  +0.698M, sign-flip p = 0.031, the smallest value six pairs can give
  (`python3 bench/v2/ablate.py compare --base Q1-quiet-base --option Q1-quiet-fused-rollout --metric sps`).
- **How it was run.** `bench/v2/pair.sh Q1-quiet-base Q1-quiet-fused-rollout 301 306 -- --fused-rollout`: one seed
  of the base row, then the same seed of the option row. Commit 9f14d27, built in a clean checkout.
- **The machine.** Mac16,10 (M4, 4 performance and 6 efficiency cores, 16 GB), macOS 26.5.1 (25F80), on mains
  power. The runs started 7 minutes after a reboot and took 2.5 minutes. Swap in use: 0 MB before every run and
  after the last. Free memory: 86% before, 87% after. No thermal or performance warning was recorded. The Mac did
  not sleep during any run. It was not idle: the one-minute load average was 3.5 before the first run and 1.7
  after the last (indexing after the reboot, a browser and a terminal), and no other heavy job was running.
- **What this figure is.** A measured reading of one step on a quiet Mac. It is not the gate's figure: the gate
  measures the final build over 30 runs.
- The first reading, before the reboot with 3.5 GB of swap in use, was 5.53–5.59M without the flag and 6.18–6.24M
  with it (three interleaved runs each, exploratory, not recorded as rows).

### Step 4a: the training forward in one dispatch (`--fused-train-fwd`)

The training forward up to the heads was 1 + 2 × layers dispatches per minibatch: the encoder, then a projection
and a scan over time for each layer. One kernel (`shaders/fused.metal`) now does all of it for 64 rows per
threadgroup and writes what the backward pass reads. **Kept:** same bits, and faster.

- **Same bits.** `./metalpuffer --test-algo` (`fused_train_fwd`) compares 3.1 million values at 8, 16, 32 and 64
  steps per sequence and finds none that differs. In the six pairs below, each seed's saved checkpoint is the same
  file with and without the flag. (The logged training return differs in five of the six pairs. That is the
  logging difference described under Phase 1's notes; the checkpoints are identical.)
- **What it took.** The first version differed from the unfused kernels in about 3 values in 10,000, each by one
  half-float step. The cause was the scan's loop over a chunk's 8 steps: the compiler unrolled it, and its 8
  copies of the state update round differently from the unfused kernel's single copy. More than 20 ways of
  writing the update were tried with the loop unrolled (plain, explicit fused multiply-adds, forms that block
  contraction, forms that divide by the sigmoid's denominator): 18 to 42 of 153,600 first-layer states differed
  with every one of them. With the plain form on a larger sample, none of 571 differences was on a row where an
  episode ended, where the update has no previous state to mix in. With the loop kept as a loop (its bound is a
  value the compiler cannot know), the plain form matches on every value, checked on up to 28 million.
- **Speed, exploratory** (the cross-platform benchmark's scoring ran beside it on six CPU processes; swap 0 MB):

| Row | Seeds | Steps/s, each run | Median |
|---|---|---|---|
| S4a-fused-rollout (Phase 1's flags and `--fused-rollout`) | 301–306 | 5.938M, 5.912M, 5.673M, 5.738M, 5.697M, 5.681M | 5.72M |
| S4a-fused-train-fwd (adds `--fused-train-fwd`) | 301–306 | 6.277M, 6.055M, 5.943M, 5.967M, 6.018M, 6.047M | 6.03M |

- Paired by seed: +0.278M steps/s (+4.8%), 95% t interval +0.191M to +0.365M, bootstrap interval +0.207M to
  +0.329M, sign-flip p = 0.031
  (`python3 bench/v2/ablate.py compare --base S4a-fused-rollout --option S4a-fused-train-fwd --metric sps`).
  Run with `bench/v2/pair.sh S4a-fused-rollout S4a-fused-train-fwd 301 306 --save -- --fused-rollout --
  --fused-rollout --fused-train-fwd` at commit 046d2cc.
- **Why the gain is small.** `MP_PROFILE_KERNELS` (exploratory): the kernel takes 4.32 ms of GPU time per
  iteration, against 5.06 ms for the three groups of kernels it replaces (encoder 0.84, projections 2.06, scans
  2.16). The dispatches it removes were a small part of that time; the products and the gates' exponentials are
  the rest, and the kernel does the same amount of both.

**The scan, second version (commit 4d2a1f4).** Timing the kernel with parts removed showed where its 4.1 ms went
(exploratory): 2.7 ms without the scan, and almost nothing for the exponentials. The scan cost 1.3 ms because it
walked each sequence's steps across SIMD lanes: every thread ran 128 shuffle-and-select steps per layer to advance
the 4 it owned. Now each thread leaves its row's gate inputs in threadgroup memory, and one thread per sequence and
pair of columns runs the unfused kernel's loop over them.

- **Same bits again**, by the same check, and each of the six seeds below saves the same checkpoint with and
  without the flag. The sigmoid and the tanh have to be computed inside the loop over time, as the unfused kernel
  does: computed ahead of it, 1,119 of 3.1 million values land one half-float step away. That variant was
  0.13 ms faster (3.72 ms against 3.85 ms) and was not kept.
- **Speed, exploratory** (the scoring job beside it; swap 0 MB):

| Row | Seeds | Steps/s, each run | Median |
|---|---|---|---|
| S4a2-fused-rollout (Phase 1's flags and `--fused-rollout`) | 301–306 | 6.074M, 5.944M, 5.955M, 5.941M, 5.941M, 5.950M | 5.95M |
| S4a2-fused-train-fwd (adds `--fused-train-fwd`) | 301–306 | 6.301M, 6.271M, 6.267M, 6.265M, 6.267M, 6.286M | 6.27M |

- Paired by seed: +0.309M steps/s (+5.2%), 95% t interval +0.266M to +0.352M, bootstrap interval +0.258M to
  +0.327M, sign-flip p = 0.031. The kernel takes 3.85 ms of GPU time per iteration, against 4.1 ms for the first
  version and 5.06 ms unfused.
- **What is left in the kernel.** About 1.1 ms is still the scan: its loop over time is serial, and while one
  SIMD group runs it the threadgroup's other seven wait. A scan that combines steps in parallel (the state
  update is a chain of affine maps) would remove most of that, but it rounds differently from the sequential
  update, so it would need the learning check instead of identical checkpoints. Not tried yet.

### Step 4b: a layer's backward pass in one dispatch (`--fused-train-bwd`)

A layer's backward pass was four kernels: the scan over time (which wrote the gate gradients, 192 bytes a row, to
device memory), the input gradient and the weight gradient (which each read them back), and the reduce of the
weight gradient's partial sums. One kernel now does the scan, both products and the bias gradient for 64 rows per
threadgroup, with the gate gradients in threadgroup memory. **Kept:** not the same bits, inside the bounds
PLAN.md set before the kernel existed; the learning check passes; faster by a paired interval above zero. The
gain is less than half of what I estimated.

- **Not the same bits, by design.** The scan composes each 8-step chunk's affine maps in three rounds of lane
  shuffles, and the gradient sums add in another order. The three checks of PLAN.md's "Step 4b's check", at
  commit 6bf1fb6:
  1. One layer: 28 of 426,240 gate gradients differ from the unfused kernels', none by more than one half-float
     step.
  2. Four layers: every gradient tensor is within 1e-3 of its largest magnitude. The worst is the gradient handed
     to the encoder at 32 steps per sequence, 4.9e-4; the weight and bias gradients are within 4.7e-5.
  3. `./metalpuffer --test-grad`, 28 of 28 rows pass. The two new rows on the matched shape (3 layers, hidden 32)
     give 7.994e-4 unfused and 7.991e-4 fused, against a bound of 5e-3.
- **The first run failed check 2, and my first response to that was wrong.** The gradient handed to the encoder
  was 1.3e-3 to 1.5e-3 off. I amended the bound for that tensor (commit 02a41c6), then looked for a cause
  instead and found one: the kernel kept the highway's share of the input gradient in a register, and fast math
  dropped its rounding to half, which the unfused kernels perform by storing it. A quarter of every layer's
  outputs were one half-float step off. The kernel now keeps the half's bits (through an exclusive-or with a
  zero the compiler cannot see), the bias gradient sums gate gradients before their rounding as the unfused scan
  does, and the amendment is withdrawn. PLAN.md has the record. No gradient-test, learning or speed result
  existed at either point.
- **Learning check: passes.** Seeds 301–312, saved and scored by the evaluator:

| Row | Evaluator score, each seed | Mean |
|---|---|---|
| L4b-base (Phase 1's flags, `--fused-rollout --fused-train-fwd`) | 826, 840, 801, 832, 768, 821, 786, 811, 771, 766, 857, 721 | 800.0 |
| L4b-fused-bwd (adds `--fused-train-bwd`) | 819, 789, 832, 857, 827, 721, 818, 783, 774, 832, 802, 808 | 805.2 |

  Paired by seed: +5.2, 95% t interval −30.2 to +40.6, bootstrap interval −27.8 to +33.1, sign-flip p = 0.75
  (`python3 bench/v2/ablate.py compare --base L4b-base --option L4b-fused-bwd --learning-check` prints
  `LEARNING CHECK: PASS`). Twelve seeds cannot show that a difference under about 30 points is absent. The base
  row's score is the same as `C12-winner`'s on each of the 12 seeds, as it should be: its two flags are
  bit-identical.
- **Speed, exploratory** (the same 24 runs; the cross-platform benchmark's scoring ran beside them on six CPU
  processes; swap 0 MB):

| Row | Steps/s, seeds 301–312 | Median |
|---|---|---|
| L4b-base | 6.607M, 6.620M, 6.593M, 6.593M, 6.416M, 6.324M, 6.351M, 6.325M, 6.324M, 6.504M, 6.610M, 6.625M | 6.55M |
| L4b-fused-bwd | 7.019M, 7.010M, 6.987M, 6.671M, 6.632M, 6.618M, 6.625M, 6.628M, 6.634M, 7.012M, 7.016M, 7.006M | 6.83M |

  Paired by seed: +0.330M steps/s (+5.1%), 95% t interval +0.260M to +0.401M, bootstrap interval +0.258M to
  +0.381M, sign-flip p = 0.0005 (`… compare --base L4b-base --option L4b-fused-bwd --metric sps`). Run with
  `bench/v2/pair.sh L4b-base L4b-fused-bwd 301 312 --save -- --fused-rollout --fused-train-fwd --
  --fused-rollout --fused-train-fwd --fused-train-bwd`.
- **Why the gain is small.** `MP_PROFILE_KERNELS` (exploratory): the kernel and its reduce take 7.64 ms of GPU
  time per iteration, against 8.79 ms for the kernels they replace (scan 3.85, input gradient 2.88, weight
  gradient 2.07). I had estimated about 4.5 ms by counting the products' arithmetic and the bytes read. Timing
  the kernel with parts removed (exploratory; one profiled run each, in a copy of the sources; removals do not
  add up, because the GPU overlaps work) shows what that count missed:

| Removed from the kernel | ms per iteration |
|---|---|
| nothing | 7.62 to 7.67 |
| the reduce of the partial sums | 7.33 |
| the input-gradient product | 7.23 |
| the weight-gradient product | 6.63 |
| both products | 6.65 |
| the loads of the layer's activations from device memory | 6.32 |
| both products and those loads | 4.57 to 4.88 |
| those, and the barriers | 3.98 |
| those, and the copy of the weights into threadgroup memory | 4.20 |
| products, loads, barriers, weight copy, scan shuffles, every write | 2.60 |
| the same, and the gates' exponentials | 1.97 |
| the same, and the first phase's arithmetic (gates and scan maps) | 1.06 |
| the same, and the second phase's arithmetic (carry, gate gradients) | 1.53 |
| the same, and the output's arithmetic | 2.22 |
| everything: an empty kernel and the reduce | 0.21 to 0.30 |

  The two products are 6.4 billion floating-point operations an iteration (calculated) and cost 1.0 ms when
  removed alone, 1.4 to 1.7 ms once the loads are gone. The arithmetic done one element at a time (gates, their
  gradients, the scan's maps) is about 3 ms: far fewer operations than the products, at a higher cost. My reading,
  not measured: a SIMD group's matrix product does 512 multiply-adds in one operation, and everything else does
  32. The loads are 1.3 to 2.1 ms, the barriers about 0.6, the weights' copy about 0.4, the reduce 0.3. So
  counting operations and bytes overstates what fusing can win here: the per-element work is the larger share,
  and the unfused scan kernel (3.85 ms) does the same per-element work.
- **Two probes that did not help.** Fewer, larger threadgroups: 7.69 ms with 64 and 8.28 ms with 32, against
  7.62 with 128. Taking the previous step's state from the neighbouring lane by a shuffle instead of loading it:
  10.72 ms; I do not know why, and it is not kept.

### Step 4c: the fused forward gathers the observations (`--fused-gather`)

Before each minibatch a kernel copied its observations out of the rollout's storage, one thread for every 4
values: two million threads a minibatch, 0.72 ms of GPU time per iteration (of 0.83 ms for the whole gather). With
the flag the fused forward reads each row's observation from the rollout's storage itself, through the minibatch's
permutation, and writes the copy the encoder's backward pass reads. **Kept:** same bits, and faster.

- **Same bits.** `./metalpuffer --test-algo` (`fused_gather`): 0 of 3,125,760 outputs and 0 of 532,800 gathered
  observations differ from a plain gather followed by the same kernel. On each of the six seeds below the saved
  checkpoint is the same file with and without the flag.
- **Speed, exploratory** (commit 191e8c2; the cross-platform benchmark's scoring ran beside it on ten CPU
  processes; swap 0 MB):

| Row | Seeds | Steps/s, each run | Median |
|---|---|---|---|
| S4c-base (Phase 1's flags, `--fused-rollout --fused-train-fwd --fused-train-bwd`) | 301–306 | 7.038M, 7.022M, 6.934M, 6.971M, 6.638M, 6.545M | 6.95M |
| S4c-fused-gather (adds `--fused-gather`) | 301–306 | 7.112M, 7.199M, 7.211M, 6.984M, 6.801M, 6.657M | 7.05M |

- Paired by seed: +0.136M steps/s (+2.0%), 95% t interval +0.040M to +0.232M, bootstrap interval +0.073M to
  +0.206M, sign-flip p = 0.031
  (`python3 bench/v2/ablate.py compare --base S4c-base --option S4c-fused-gather --metric sps`). Run with
  `bench/v2/pair.sh S4c-base S4c-fused-gather 301 306 --save -- --fused-rollout --fused-train-fwd
  --fused-train-bwd -- --fused-rollout --fused-train-fwd --fused-train-bwd --fused-gather`.
- **Less than the ceiling.** With the gather of observations skipped and nothing in its place (the run then learns
  nothing; four pairs, exploratory) the engine was 3.6% faster. The flag gets 2.0% because the forward takes the
  work on: `MP_PROFILE_KERNELS` (exploratory) gives 0.83 to 0.11 ms for the gather and 3.67 to 3.90 ms for the
  forward.
- **How the loads are written matters more than how many there are.** The first version of the flag made the
  forward 0.42 ms slower (3.96 to 4.38 ms). Its store to device memory sat between the two loads of each thread,
  and each load computed its row's address with two integer divisions. With each row's address computed once per
  tile and both loads ahead of the stores, the forward with the flag takes 3.90 ms, and without the flag it went
  from 3.87 to 3.67 ms. That second change is in the kernel `--fused-train-fwd` already used: its check still
  finds no differing value, and the base row above saves the same checkpoint as `L4b-fused-bwd` (the build before
  it) on all six seeds.
- **Leads the probes ruled out** (exploratory, one or two profiled runs each, in a copy of the sources). I had
  taken memory traffic for the forward's main cost; it is not. The forward without any of its stores to device
  memory: 3.39 ms against 3.89. The forward reading its weights from device memory instead of copying them into
  threadgroup memory for each tile: 3.89 and 3.93 ms against 3.86. The backward the same way: 7.71 and 7.90 ms
  against 7.60 to 8.03. The backward without its carry loop: 7.78 ms. The backward with 32-bit row offsets:
  7.59 ms against 7.60 to 7.92.
