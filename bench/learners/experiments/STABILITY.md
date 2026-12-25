# Fixed-workload MiniGrid results on a base M4

These measurements explain why the follow-ups tested [late PPO passes](../epochs/REPEAT.md)
and [RedBlueDoors reliability](../reliability/PLAN.md). They use the
[replication build](SOURCES.md) and the [original recipes](../configs/confirm.json).
The follow-ups used fresh seeds.

Each launch trained 512 independent policies for one million decisions
per policy, with 16 environments each. All 350 processes exited in under
60 seconds. Each task had 20 consecutive launches except Empty 8, which
had 50. Training time includes optimizer updates. Exit time also includes
setup, seven evaluations and teardown. All times below are in seconds.

The [launch summaries](../raw/endurance.csv) include all 350 launches.
Each row covers 512 consecutive learner seeds starting at `first_seed`.
The CSV contains aggregate measurements. The full logs with individual
policy results are stored separately.

| Task | Launches | Median training | Median exit | Slowest exit | Below target | Zero wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Empty 5 | 20 | 2.940 | 3.139 | 3.178 | 0 | 0 |
| Empty 8 | 50 | 2.953 | 3.196 | 3.222 | 4 | 4 |
| Empty 16 | 20 | 12.813 | 13.196 | 13.267 | 30 | 30 |
| DoorKey | 20 | 21.207 | 22.126 | 22.178 | 4 | 4 |
| FourRooms | 20 | 16.981 | 17.467 | 18.050 | 1 | 1 |
| KeyCorridor | 20 | 35.807 | 36.913 | 37.080 | 1 | 0 |
| SimpleCrossing | 20 | 15.364 | 15.962 | 16.035 | 12 | 11 |
| LavaGap | 20 | 17.029 | 17.412 | 17.506 | 32 | 0 |
| Dynamic Obstacles | 20 | 18.004 | 18.427 | 18.897 | 5 | 5 |
| MultiRoom | 20 | 30.230 | 30.553 | 30.639 | 28 | 27 |
| Memory | 20 | 39.376 | 39.777 | 40.937 | 45 | 0 |
| Unlock | 20 | 18.848 | 19.331 | 19.392 | 0 | 0 |
| Fetch | 20 | 18.062 | 18.426 | 18.474 | 0 | 0 |
| PutNear | 20 | 18.811 | 19.136 | 19.163 | 0 | 0 |
| RedBlueDoors | 20 | 21.054 | 22.130 | 22.207 | 286 | 232 |
| Obstructed Maze | 20 | 38.883 | 40.111 | 40.399 | 0 | 0 |

The last two columns count individual policies across all launches of
each task. A policy missed its [task target](../quality.py) if it won
fewer than `target_wins` of its final 100 evaluation games. Zero wins
is a subset of those misses. RedBlueDoors accounted for 286 of the 448
misses and 232 of the 314 zero-win policies across all 179,200 learners.
