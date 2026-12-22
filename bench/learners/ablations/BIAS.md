# Explicit zero-bias controls for Obstructed Maze

[Study design](BIAS_PLAN.md) · [Original combinations](RESULTS.md) · [Reproduction](README.md#zero-bias-controls)

Omitting the command-line bias leaves the interaction initializer's own trainable biases in place. In the original study, masks 1 and 5 and masks 3 and 7 therefore repeated the same starting conditions on this task. All 7,168 paired population checkpoint records in these comparisons matched exactly after excluding clocks and physical slot. The apparent zero difference in those rows gives no evidence for the effect of removing the biases.

We added two runs of 512 policies, now setting all seven initial biases to zero while keeping the four interaction weights. All 1,024 starting digests changed. The uniform control still gave identical results on every seed. These conditions reuse the 512 original seeds, with and without the public inventory estimate. The 206 commands included 1,224,000,000 training decisions, 1,061,600 held-out games and 1,400 exact checkpoint comparisons with one-learner processes.

## Paired comparisons

The control starts at 0 for the two rotation logits and −2 for the other five. The new model starts at 0 for all seven. All other options are paired within each row. Both models train all biases. The intervals resample whole learners 20,000 times. See [the criteria](PLAN.md) for the two quality bounds. The last column tests the first 100 zero-bias models against their standalone counterparts, including the absolute learning gates.

| Inventory | Steps | Control win rate | Zero-bias win rate | Δ (pp) | 95% CI | Return ratio | 95% CI | Vs control | Vs solo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| no | 100,000 | [22.67%](../raw/ablation/obstructedmaze-5.jsonl.gz) | [0.40%](../raw/bias/obstructedmaze-1.jsonl.gz) | -22.27 | [-23.31, -21.25] | 0.0136 | [0.0100, 0.0178] | absolute miss | absolute miss |
| no | 1,000,000 | [95.35%](../raw/ablation/obstructedmaze-5.jsonl.gz) | [34.41%](../raw/bias/obstructedmaze-1.jsonl.gz) | -60.93 | [-63.87, -57.89] | 0.2734 | [0.2478, 0.3003] | absolute miss | absolute miss |
| yes | 100,000 | [54.41%](../raw/ablation/obstructedmaze-7.jsonl.gz) | [2.80%](../raw/bias/obstructedmaze-3.jsonl.gz) | -51.61 | [-52.98, -50.23] | 0.0359 | [0.0284, 0.0445] | absolute miss | absolute miss |
| yes | 1,000,000 | [99.78%](../raw/ablation/obstructedmaze-7.jsonl.gz) | [82.55%](../raw/bias/obstructedmaze-3.jsonl.gz) | -17.23 | [-20.44, -14.19] | 0.7872 | [0.7554, 0.8171] | loss | pass |

## Controls and pilot

The first four rows use the paired study seeds. The last two use three pilot seeds. None of the pilot outcomes selected an option. Counts include every policy.

| Group | Inventory | Initial bias | Policies | Initial wins | 1M wins | No wins | 1M return | Train s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Study](../raw/ablation/obstructedmaze-5.jsonl.gz) | no | control | 512 | 8.09% | 95.35% | 0 | 0.7723 | 32.483 |
| [Study](../raw/bias/obstructedmaze-1.jsonl.gz) | no | zero | 512 | 0.19% | 34.41% | 138 | 0.2112 | 31.985 |
| [Study](../raw/ablation/obstructedmaze-7.jsonl.gz) | yes | control | 512 | 10.42% | 99.78% | 0 | 0.8858 | 34.999 |
| [Study](../raw/bias/obstructedmaze-3.jsonl.gz) | yes | zero | 512 | 0.34% | 82.55% | 64 | 0.6973 | 34.326 |
| [Pilot](../raw/bias-pilot/obstructedmaze-1.jsonl.gz) | no | zero | 3 | 0.33% | 40.00% | 0 | 0.2125 | 1.809 |
| [Pilot](../raw/bias-pilot/obstructedmaze-3.jsonl.gz) | yes | zero | 3 | 0.33% | 98.67% | 0 | 0.8483 | 1.810 |
