# External replay of the final policy evaluations

All 819,200 held-out games and 13,773,364 actions in the [population study](QUALITY.md) were checked in the [unmodified Python environments](https://github.com/Farama-Foundation/Minigrid/tree/08893dfd47d358fe3395bd4fd3009bb40694828f). Every task used all 512 recorded training seeds and all 100 evaluation episodes for each policy, including all unsuccessful policies.

The original study saved digests. This audit trained the same seeds again, required every recorded non-clock field at all seven checkpoints to match, then restored the final snapshots and recorded the actions in a separate evaluation. Each process reported the same weight and score digests as the original study. Replay was outside the performance measurements. This replication adds no independent seeds.

The Python check applied each action to the prescribed fresh game. It checked for premature rewards and boundaries, matched the final pose and inventory and compared termination, truncation, length and every reward at FP32 precision. It reconstructed each policy's digest from the external scores. Replaying actions tests the environment and scoring. The inference and optimizer have [separate numerical tests](ARCHITECTURE.md).

Both flags can be set on the final decision. The last column is the number of those events, included in the truncation count.

| Task | Games | Actions | Wins | Win rate | Return | Truncations | Both flags |
|---|---:|---:|---:|---:|---:|---:|---:|
| Empty 5 | 51,200 | 256,011 | 51,200 | 100.00% | 0.95500 | 0 | 0 |
| Empty 8 | 51,200 | 563,956 | 51,200 | 100.00% | 0.96128 | 0 | 0 |
| Empty 16 | 51,200 | 1,497,807 | 51,100 | 99.80% | 0.97409 | 100 | 0 |
| DoorKey | 51,200 | 861,832 | 51,200 | 100.00% | 0.97633 | 0 | 0 |
| FourRooms | 51,200 | 1,037,342 | 51,172 | 99.95% | 0.81760 | 29 | 1 |
| KeyCorridor | 51,200 | 1,313,777 | 51,181 | 99.96% | 0.91443 | 19 | 0 |
| SimpleCrossing | 51,200 | 951,850 | 50,887 | 99.39% | 0.94775 | 313 | 0 |
| LavaGap | 51,200 | 559,858 | 51,121 | 99.85% | 0.94850 | 8 | 0 |
| Dynamic Obstacles | 51,200 | 813,642 | 51,199 | 99.998% | 0.94409 | 0 | 0 |
| MultiRoom | 51,200 | 363,830 | 51,097 | 99.80% | 0.83991 | 104 | 1 |
| Memory | 51,200 | 449,959 | 51,100 | 99.80% | 0.97857 | 0 | 0 |
| Unlock | 51,200 | 485,441 | 51,200 | 100.00% | 0.97037 | 0 | 0 |
| Fetch | 51,200 | 350,647 | 51,047 | 99.70% | 0.97998 | 117 | 0 |
| PutNear | 51,200 | 355,451 | 50,955 | 99.52% | 0.79099 | 226 | 2 |
| RedBlueDoors | 51,200 | 2,050,725 | 50,106 | 97.86% | 0.96663 | 836 | 0 |
| Obstructed Maze | 51,200 | 1,861,236 | 51,100 | 99.80% | 0.88620 | 100 | 0 |

## Reproduction

The [replay instructions](EVIDENCE.md#game-and-inference-replay) generate new action records, model exports, CPU scores and rounding diagnostics. These raw files are omitted.
