# How MetalPuffer compares with published RL systems

No source we opened reports a verified time to 700 on the 118-input Breakout for any system except MetalPuffer, so no speed ranking at that score is possible. The most useful lesson for a 10-core GPU is to run enough environments to fill the cores and then cut rollouts, not to copy the thousands of environments used on large NVIDIA cards.

## Published numbers

Rows with different clocks or stopping rules cannot be ranked against each other.

| Framework | Environment | Hardware | Clock and stopping rule | Number | URL |
|---|---|---|---|---:|---|
| MetalPuffer, `gpu-short` | Breakout, 118 inputs | M4 Mac mini | Launch to hashed file of 1,024 CPU games, fixed 2,818,048 decisions, median of 30 | 664 ms | [study](../VERIFY_UNDER_100MS.md) |
| MetalPuffer, earlier CPU+GPU recipe | Same | M4 Mac mini | Training clock only, first checkpoint seen at 700 or more over 128 games, median of 30 | 0.216 s | [archive](https://github.com/New1Direction/metalpuffer/releases/tag/breakout-m4-study-1152c7c) |
| PufferLib 5.0, defaults | Same | RTX 5090 | Training clock only, reconstructed, first reach of 432, median of 30 | 0.389 s | [study](../cross-platform/RESULTS.md) |
| PufferLib 5.0, matched workload | Same | RTX 5090 | Steady steps/s, mean of 30 | 77.70M | [study](../cross-platform/RESULTS.md) |
| PufferLib 5.0 | Breakout install test | RTX 5090 | "Train a policy", with no score, seeds or stopping rule | under 1 s | [docs](https://puffer.ai/docs.html) |
| PufferLib 4.0 | Not named | RTX 5090 | Training steps/s, smaller models | over 20M | [post](https://puffer.ai/blog/4.0/) |
| legged_gym on Isaac Gym | ANYmal, uneven terrain | RTX A6000 | 1,500 policy updates, 4,096 robots | under 20 min | [paper](https://arxiv.org/pdf/2109.11978) |
| Craftax PPO | Craftax-Classic | RTX 4090 | Steps/s over the whole learning run, best worker count | 405,618 | [paper](https://arxiv.org/pdf/2402.16801) |
| PureJaxRL | CartPole-v1 and MinAtar-Breakout | Not stated beside the claim | Wall time against CleanRL, same frames | over 10x | [post](https://chrislu.page/blog/meta-disco/) |
| PQN | Not tied to one task | Not in the abstract | Speed against traditional DQN | up to 50x | [abstract](https://arxiv.org/abs/2407.04811) |

MinAtar-Breakout, MetalPuffer's 37-input `breakout` and the 118-input PufferLib game are three different tasks.

## What transfers to a 10-core GPU with shared memory

- **Whole loop on one device.** PureJaxRL and Isaac Gym gain by keeping simulation and learning on the GPU. MetalPuffer already does this, and shared memory leaves no PCIe copy to remove.
- **Wider batches, up to a limit.** The [Isaac Gym paper](https://arxiv.org/pdf/2109.11978) found that more robots helped until each one's time horizon became too short. In our reanalysis of the [archived logs](https://github.com/New1Direction/metalpuffer/releases/tag/breakout-m4-study-1152c7c), a 32-step rollout took 0.68 ms at 512 environments and 0.74 ms at 1,024. At 2,048 environments and 5M decisions, most runs missed 700.
- **Averaging weights.** An [EMA study](https://arxiv.org/abs/2411.18704), done outside RL, reports that averaging needs less learning-rate decay. Here, finishing the cosine was worth 411 points at equal experience, so the idea is worth testing.
- **Higher Muon rates.** On language-model agents, [one study](https://arxiv.org/pdf/2607.16169) found Muon stable at a larger effective step than AdamW. Tuned AdamW nearly matched it in one setting. That is weak support for this game, where the repository's own [ablation](../v2/ABLATION_V2.md) already shows a large Muon gain.

## What does not transfer

- **Training many agents at once.** PureJaxRL's largest speedup comes from training 2,048 agents in parallel. It raises total throughput and does nothing for the time one agent needs.
- **Minibatches of tens of thousands.** The Isaac Gym recipe uses them. The frontier recipe has only 16,384 decisions per rollout.
- **Dropping recurrence.** Breakout's inputs include ball velocity, so a feed-forward policy looks attractive. The [looped-depth study](../looped_m4/README.md) already tried it: the best one-layer MLP ran at 18.11M steps/s against 17.40M for MinGRU, and passed 700 on 2 of 12 seeds against 12 of 12. Those runs predate the encoder gains.

## Conflicts between sources

- PufferLib's docs say "up to 60,000,000" steps/s, while this repository measured 77.70M on one Breakout configuration. The docs do not name the workload.
- The Isaac Gym paper saw PPO struggle below 25 consecutive steps, or 0.5 s of simulated time. Sixteen Breakout decisions are below the step count and above the time, at 0.8 s. `wide-short-1024x16` tests this.

## Unresolved

- PufferLib's time to a verified 700 on an RTX 5090. The repository's ladder has 432 and 864 but no 700.
- EnvPool, Sample Factory, Brax, MLX, the minimal-RNN papers and the literature on time-to-threshold statistics were not opened within the 12-page budget.
- We found no controlled Muon-with-PPO study on small game environments.
- No number here comes from a fanless MacBook Air.
