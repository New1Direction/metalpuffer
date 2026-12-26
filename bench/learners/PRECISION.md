# Independent CPU inference in Farama MiniGrid

**819,198 of 819,200 action sequences matched.** Across 8,192 trained policies the two paths differed on 1 episode reward and 0 win indicators. The action sequences differ. These inference paths are not bit-equivalent. The CPU evaluation took 13,773,365 decisions and the Metal evaluation took 13,773,364. The additional quality check passed for **16/16 tasks**.

[Protocol](experiments/PLAN.md#independent-cpu-policy-evaluation) · [Sampling diagnostic](THRESHOLDS.md) · [Exact same-action replay](GAMES.md)

The [Python controller](reference/policy.py) consumes only direction, mission text and image from the pinned Farama package. Memory receives the original egocentric view. The other tasks use FullyObsWrapper. The controller reconstructs the spatial input, episodic features and recurrent state from reset. It uses the original evaluation seeds and integer draws, without reading the actions, absorbing states or rewards from the original run.

Each master array must match the weight digest in the first registered study. Both implementations round stored inputs, matrices and layer outputs to binary16. This independent implementation uses NumPy binary64 accumulation, nonlinearities, recurrent carry and categorical probabilities. The Metal implementation uses binary32 there. Small numerical differences can move a draw across an action boundary and change all subsequent observations. The first difference file includes the decision number, uniform draw and CPU cumulative probabilities. It does not identify an individual instruction as the cause.

The two systems must still give the same reward, termination and truncation on every matching action sequence. See the [separate replay](GAMES.md) for all GPU action sequences, including games that diverge under resampling. This diagnostic never substitutes CPU results for native measurements.

## Differences by task

Each row covers 512 policies with 100 episodes each. Policies and tapes count any difference in actions. Score counts any change in reward after binary32 rounding. Win counts changes to the win indicator. The counts can overlap.

| Task | Policies | Tapes | Score | Win | Metal decisions | CPU decisions |
|---|---:|---:|---:|---:|---:|---:|
| Empty 5 | 0 | 0 | 0 | 0 | 256,011 | 256,011 |
| Empty 8 | 0 | 0 | 0 | 0 | 563,956 | 563,956 |
| Empty 16 | 1 | 1 | 0 | 0 | 1,497,807 | 1,497,807 |
| DoorKey | 0 | 0 | 0 | 0 | 861,832 | 861,832 |
| FourRooms | 0 | 0 | 0 | 0 | 1,037,342 | 1,037,342 |
| KeyCorridor | 0 | 0 | 0 | 0 | 1,313,777 | 1,313,777 |
| SimpleCrossing | 0 | 0 | 0 | 0 | 951,850 | 951,850 |
| LavaGap | 1 | 1 | 1 | 0 | 559,858 | 559,859 |
| Dynamic Obstacles | 0 | 0 | 0 | 0 | 813,642 | 813,642 |
| MultiRoom | 0 | 0 | 0 | 0 | 363,830 | 363,830 |
| Memory | 0 | 0 | 0 | 0 | 449,959 | 449,959 |
| Unlock | 0 | 0 | 0 | 0 | 485,441 | 485,441 |
| Fetch | 0 | 0 | 0 | 0 | 350,647 | 350,647 |
| PutNear | 0 | 0 | 0 | 0 | 355,451 | 355,451 |
| RedBlueDoors | 0 | 0 | 0 | 0 | 2,050,725 | 2,050,725 |
| Obstructed Maze | 0 | 0 | 0 | 0 | 1,861,236 | 1,861,236 |

## Sensitivity of learning outcomes

Each confidence interval uses 20,000 paired resamples of entire policies. The protocol requires both mean success rates to meet the task threshold, a lower confidence bound of 0.98 for CPU / Metal mean return and a lower bound of −2 percentage points for CPU minus Metal success. This compares inference on the same exports. The training non-inferiority test remains in [the paired quality report](QUALITY.md).

| Task | Metal return | CPU return | Metal wins % | CPU wins % | CPU reach / 512 | 95% return ratio CI | 95% wins Δ CI (pp) | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty 5 | 0.9549980 | 0.9549980 | 100.0000 | 100.0000 | 512 | [1.000000, 1.000000] | [0.000000, 0.000000] | pass |
| Empty 8 | 0.9612762 | 0.9612762 | 100.0000 | 100.0000 | 512 | [1.000000, 1.000000] | [0.000000, 0.000000] | pass |
| Empty 16 | 0.9740931 | 0.9740931 | 99.8047 | 99.8047 | 511 | [1.000000, 1.000000] | [0.000000, 0.000000] | pass |
| DoorKey | 0.9763291 | 0.9763291 | 100.0000 | 100.0000 | 512 | [1.000000, 1.000000] | [0.000000, 0.000000] | pass |
| FourRooms | 0.8176000 | 0.8176000 | 99.9453 | 99.9453 | 512 | [1.000000, 1.000000] | [0.000000, 0.000000] | pass |
| KeyCorridor | 0.9144305 | 0.9144305 | 99.9629 | 99.9629 | 512 | [1.000000, 1.000000] | [0.000000, 0.000000] | pass |
| SimpleCrossing | 0.9477475 | 0.9477475 | 99.3887 | 99.3887 | 509 | [1.000000, 1.000000] | [0.000000, 0.000000] | pass |
| LavaGap | 0.9485016 | 0.9485015 | 99.8457 | 99.8457 | 511 | [1.000000, 1.000000] | [0.000000, 0.000000] | pass |
| Dynamic Obstacles | 0.9440932 | 0.9440932 | 99.9980 | 99.9980 | 512 | [1.000000, 1.000000] | [0.000000, 0.000000] | pass |
| MultiRoom | 0.8399126 | 0.8399126 | 99.7988 | 99.7988 | 511 | [1.000000, 1.000000] | [0.000000, 0.000000] | pass |
| Memory | 0.9785686 | 0.9785686 | 99.8047 | 99.8047 | 510 | [1.000000, 1.000000] | [0.000000, 0.000000] | pass |
| Unlock | 0.9703710 | 0.9703710 | 100.0000 | 100.0000 | 512 | [1.000000, 1.000000] | [0.000000, 0.000000] | pass |
| Fetch | 0.9799839 | 0.9799839 | 99.7012 | 99.7012 | 512 | [1.000000, 1.000000] | [0.000000, 0.000000] | pass |
| PutNear | 0.7909940 | 0.7909940 | 99.5215 | 99.5215 | 512 | [1.000000, 1.000000] | [0.000000, 0.000000] | pass |
| RedBlueDoors | 0.9666252 | 0.9666252 | 97.8633 | 97.8633 | 501 | [1.000000, 1.000000] | [0.000000, 0.000000] | pass |
| Obstructed Maze | 0.8862039 | 0.8862039 | 99.8047 | 99.8047 | 512 | [1.000000, 1.000000] | [0.000000, 0.000000] | pass |

## Reproduction

The [replay instructions](EVIDENCE.md#game-and-inference-replay) generate new action records, model exports, CPU scores and rounding diagnostics. These raw files are omitted.
