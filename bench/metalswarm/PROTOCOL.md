# Evidence protocol

Every research agent and every experiment follows this file. `ledger.py`
enforces what can be checked by a program. Adapted from the deep-research and
research-visuals skills in [google-gemini/demolab](https://github.com/google-gemini/demolab)
(Apache-2.0). [Campaign guide](CAMPAIGN.md#what-came-from-demolab) lists what was kept
and what was changed.

## What is being optimized

The frontier recipe is `gpu-short` in [bench/learning](../learning/README.md),
scored through [bench/verification](../verification/run.py). 512 environments,
32-decision horizon, one 32-wide MinGRU layer, four Muon/PPO minibatches, 172
rollouts, 688 updates, 2,818,048 decisions. The clock runs from just before
the trainer is spawned until the CPU score file is written and hashed.

Published medians, all from an **M4 Mac mini with a fan**, 30 seeds
([source](../VERIFY_UNDER_100MS.md)). They are planning numbers. They are not
a baseline for a fanless MacBook Air. The campaign measures its own.

| Phase key | Interval | Mac mini median |
|---|---|---:|
| `train` | launch to trainer exit | 388 ms |
| `verify` | trainer exit to hashed score file | 280 ms |
| `total` | launch to hashed score file | 664 ms |

Inside `train`, the native log covers about 356 ms for 172 rollouts, or 2.07
ms per rollout. The remaining 44 to 46 ms, by the fusion agent's reading of
the archived runs, is process start, device and pipeline setup, export and
exit. Throughput is about 7.9M decisions/s at 512
environments. The same engine reaches 17 to 19M at 4,096 environments, where
it needs far more decisions to learn.

## A hypothesis is one JSON object

Agents write a JSON array to `ledger/inbox/<agent>.json`.

| Field | Rule |
|---|---|
| `slug` | kebab-case, unique |
| `agent` | one of the six agent keys |
| `title` | one sentence, a claim that could be false |
| `mechanism` | why it should work on this hardware, two to five sentences |
| `objective` | `time_to_700`, `throughput` or `utilization` |
| `phase` | `train` or `verify`. The saving cannot exceed that phase |
| `saving_ms` | `[low, mid, high]` off the published phase median, for the frontier recipe. Zero is allowed. Show the arithmetic in `estimate_basis` |
| `estimate_basis` | the arithmetic, from numbers in `evidence` |
| `confidence` | 0 to 1, the probability that the mid saving or better survives confirmation |
| `complexity` | 1 flag only, 2 under 50 lines, 3 under 300 lines, 4 new kernel or subsystem, 5 research project |
| `compute_minutes` | M4 minutes for screen plus confirmation. One frontier launch takes about 5 s with cooldown |
| `semantics` | `exact` same bits, `numeric` same math with different rounding, `learning` changes what is learned |
| `regressions` | list of concrete things that could get worse |
| `prior_art` | what this repository already tried that is closest, with a path, or `none found` plus the search used |
| `evidence` | at least two items. See below |
| `experiment` | `kind` is `flags`, `env` or `patch`. `change` states the exact flags, variables or files. `measure` names the metric. `falsified_if` states a numeric result that kills the hypothesis |

### Evidence items

- `{"kind": "code", "path": "src/ppo.mm", "line": 1187, "quote": "..."}`. The
  quote must occur verbatim within 40 lines of `line`. The ledger checks this.
- `{"kind": "artifact", "path": "bench/...", "quote": "..."}`. Must occur
  verbatim in the file. The ledger checks this.
- `{"kind": "web", "url": "https://...", "quote": "...", "opened": true}`.
  Primary sources only. `opened` is true only if the agent read the page
  itself. A search snippet is `opened: false` and cannot support a hypothesis
  alone.

## Rules for agents

1. Look in the repository first. It holds hundreds of earlier trials. A
   hypothesis that repeats a rejected trial must say what is different.
2. Never invent a number. Label an estimate as an estimate and show its inputs.
3. Return partial verified findings and the remaining gaps when the search
   budget runs out. Do not loop.
4. Report conflicts between sources. Do not average them away.
5. Nothing that changes the environment, rewards, observation contents, game
   count, evaluator, clock or seeds. No pretrained weights. A faster evaluator
   must reproduce the episode file byte for byte.
6. An idea with no falsifier is not a hypothesis. Leave it out.

## Acceptance

`judge.py` holds the rules. They are fixed when a campaign starts.

The published recipe misses 700 on 4 of 247 archived seeds, 1.6% (95%
interval 0.6 to 4.1%), and scores below 800 on 22. A rule that every seed must
reach 700 would therefore reject the unchanged recipe in about 18% of 12-seed
blocks. The campaign instead compares miss counts with the control on the same
seeds. It rejects a candidate whose excess two identical recipes would reach
at most 5% of the time.

**No loss of score is accepted.** The owner decided this on 2026-12-25. Before, a
change could pass if its loss was shown to be under 8.5 points. In
4,000 resamplings of the twin's scores, that rule never rejected the real 3-point
loss from stopping early. For a change that sends training down another path, 160
pairs show a real 3-point loss only 15% of the time, so "none detected" would mean
little. A change
now passes if every policy is bit-identical, or if its score is shown to be at
least as good.

| Stage | Seeds | Rejects when |
|---|---|---|
| Gates (patches) | none | the patch touches a locked file, the build fails, gradients or engine tests fail, or the 30M-transition environment parity test fails |
| Screen | 12 pairs | a candidate launch fails where control finished, an `exact` claim changes one weight or episode hash, the excess of misses passes its limit, or the 80% interval already excludes a useful gain or an acceptable score |
| Confirm | up to 160 fresh pairs, futility check halfway | any of the above, the gain's interval includes zero, or the score's lower 95% bound is below the control's |
| Cold | 5 clean pairs, first launch of fresh builds | the 80% interval shows slower cold launches |
| Audit | 5 policies | the unmodified single-process evaluator does not reproduce the episode file byte for byte |

Before each launch the runner waits until other processes use at most 9% of
the GPU, and a pair counts as contaminated when they took more than 20% during
a launch. Both limits come from [bench.sh](../bench.sh). Thermal pressure or
swap growth during a launch contaminates it too. A contaminated pair is left
out of the timing and stays in the scores. The runner replaces it with a new
seed, up to half the stage's size. Below three quarters of the planned clean
pairs, every stage is inconclusive.
