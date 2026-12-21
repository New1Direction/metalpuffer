# Independent MiniGrid learners on Apple silicon

Run independent PPO policies in one Metal dispatch. Each learner has its own
weights, optimizer state, random streams and checkpoints. The command below
trains four policies on Empty 5×5 with 16 environments per policy.

## Quick start

Run from the repository root on a Mac with Apple silicon and the Xcode
command line tools. The trainer compiles its Metal kernels at runtime.

```sh
make metalpuffer
./metalpuffer --minigrid-help
./metalpuffer --env minigrid-empty-5x5 --learners 4 --seeds 31,32,33,34 \
  --envs-per-learner 16 --steps-per-learner 4096 --eval-episodes 8 --jsonl -
```

The last JSON line should report 16,384 training decisions and zero faults.
Evaluation decisions have a separate counter. This short run checks the
training path. Use `--dry-run` to inspect the configuration before allocating
GPU buffers.

## What the checks cover

| Check | Recorded M4 result | Reproduce from the repository root |
| --- | --- | --- |
| Disjoint learner state | [512 exact resumes, 8,192 distinct streams](raw/isolation-512.jsonl) | `python3 bench/learners/tests/population.py` |
| Order and checkpoint perturbations | [511 unaffected peers after each single-learner change](raw/isolation-512.jsonl) | `python3 bench/learners/tests/isolation.py` runs a smaller four-learner check |
| Environment parity | [16 tasks, one million decisions each](raw/parity.jsonl) | Follow [the Farama setup and replay steps](ENVIRONMENTS.md) |
| Policy inputs | [96 symbolic cases](raw/camera.jsonl) and [64 RGB cases](raw/pixels.jsonl) | Run the camera and pixel tests in the same [reference environment](ENVIRONMENTS.md) |

For the mathematical checks, install NumPy in a Python environment and run
`python3 bench/learners/tests/updates.py`. The script compares PPO updates
against a separate double-precision implementation. Run
`python3 bench/learners/tests/search.py` for grouped search, including
standalone replay, halving and population-based training.

The recorded checks address reproducibility and correctness. They do not
establish a learning threshold or a speed comparison. The branch includes
compact check results and omits trained weights and long benchmark campaigns.

See [trainer design](ARCHITECTURE.md), [parallel search](SEARCH.md) and
[implementation credits and licenses](../../envs/minigrid/NOTICE.md).
