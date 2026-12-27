# NAVIX controls on the same Mac

[Protocol and diagnostic bounds](PLAN.md) · [Native parity](../ENVIRONMENTS.md)
· [NAVIX source](https://github.com/epignatelli/navix/blob/d69e51506e2753d37eadcb46970d55710eeed4f0/navix/agents/ppo.py)

The comparison has three explicit modes. The stock name in the table
below refers to a separate JAX environment. All native MiniGrid names
in MetalPuffer select the Farama registration.

| Mode | Training implementation | Environment | Use |
|---|---|---|---|
| `metal` | MetalPuffer FP32 PPO, Metal | Farama mode, Metal | Matched recipe |
| `matched` | Pinned NAVIX PPO, JAX | Farama mode, CPU callback | Matched recipe |
| `stock` | Pinned NAVIX PPO with default MLP towers, JAX | Pinned NAVIX, JAX | Independent software control |

The outer function in [Experiment](https://github.com/epignatelli/navix/blob/d69e51506e2753d37eadcb46970d55710eeed4f0/navix/experiment.py) maps **whole
training runs** over random keys. The [PPO implementation](https://github.com/epignatelli/navix/blob/d69e51506e2753d37eadcb46970d55710eeed4f0/navix/agents/ppo.py)
scans rollouts and updates inside that map. We compile and time that
same outer map directly. Each rollout maps environment transitions
across lanes. The mapped states, optimizer slots and parameters are
separate. [worker.py](worker.py) blocks on the output pytree before
stopping its clock. It records the platform JAX selected.

[agents.py](agents.py) supplies the two custom interfaces in matched
mode. The architecture is the same for the two engines. No PPO
implementation is copied into this harness. [bridge.cpp](bridge.cpp)
uses the portable native environment that was checked against Farama.
The callback consumes and returns the entire lane state, with no mutable
worlds hidden behind the JAX API. JAX can batch the callbacks. This
crossing still costs host time on every tick. The shared CPU evaluator
uses its own FP32 accumulation order and scores both sets of exported
weights with identical action streams. It is outside training and
inside time through score. [verify.py](verify.py) tests both the
transitions and the learning update on a single common tape.

## Why the stock games are separate

The pin uses [deferred autoreset, gamma 0.99, zero time penalty and a
default limit of four times the map area](https://github.com/epignatelli/navix/blob/d69e51506e2753d37eadcb46970d55710eeed4f0/navix/environments/environment.py).
The stock games here expose [symbolic tensors](https://github.com/epignatelli/navix/blob/d69e51506e2753d37eadcb46970d55710eeed4f0/navix/observations.py)
with JAX keys, [actions](https://github.com/epignatelli/navix/blob/d69e51506e2753d37eadcb46970d55710eeed4f0/navix/actions.py) and the registered task's
[reward functions](https://github.com/epignatelli/navix/blob/d69e51506e2753d37eadcb46970d55710eeed4f0/navix/rewards.py). A win normally yields one.
The matched games expose the selected Farama observations, PCG64 resets,
and a success reward of 1 − 0.9 × elapsed / limit. Timeouts count as
done in both training configurations. Even when geometry agrees, the
algorithms for sampling and the observations need separate checks.
Numeric seeds are paired only for the matched games.

| Family and source in NAVIX | Farama limit | Stock limit | Relevant difference or constraint |
|---|---:|---:|---|
| [Empty](https://github.com/epignatelli/navix/blob/d69e51506e2753d37eadcb46970d55710eeed4f0/navix/environments/empty.py) 5, 8 and 16 | 100, 256, 1024 | 100, 256, 1024 | Fixed start, direction and goal agree. Reward and reset accounting differ. |
| [DoorKey 8](https://github.com/epignatelli/navix/blob/d69e51506e2753d37eadcb46970d55710eeed4f0/navix/environments/door_key.py) | 640 | 256 | Stock starts at (1,1) facing east. Farama samples the left room and direction. Door row ranges differ too. |
| [FourRooms](https://github.com/epignatelli/navix/blob/d69e51506e2753d37eadcb46970d55710eeed4f0/navix/environments/four_rooms.py) | 100 | 1444 | Both use 19 by 19 rooms with variable openings. Stock allows a much longer search. |
| [KeyCorridor S3R3](https://github.com/epignatelli/navix/blob/d69e51506e2753d37eadcb46970d55710eeed4f0/navix/environments/key_corridor.py) | 270 | 196 | Farama requires picking up a target ball. Stock uses a goal tile and fixed-shape connectivity with permanently locked placeholder doors. |
| [SimpleCrossing S9N1](https://github.com/epignatelli/navix/blob/d69e51506e2753d37eadcb46970d55710eeed4f0/navix/environments/crossings.py) | 324 | 324 | Both use a wall crossing with a passable gap. Their random layouts do not share a seed mapping. |
| [LavaGap S7](https://github.com/epignatelli/navix/blob/d69e51506e2753d37eadcb46970d55710eeed4f0/navix/environments/lava_gap.py) | 196 | 196 | Goal and lava outcomes have a different win reward and sampling streams. |
| [Dynamic Obstacles 8](https://github.com/epignatelli/navix/blob/d69e51506e2753d37eadcb46970d55710eeed4f0/navix/environments/dynamic_obstacles.py) | 256 | 256 | Farama uses three actions and penalizes a collision with −1. Stock includes pickup and terminates on ball pickup or hit, with a goal reward. |
| [MultiRoom N2-S4](https://github.com/epignatelli/navix/blob/d69e51506e2753d37eadcb46970d55710eeed4f0/navix/environments/multi_room.py) | 40 | 40 | Both are two-room episodes. Stock uses bounded JAX placement attempts. |
| [Memory S9](https://github.com/epignatelli/navix/blob/d69e51506e2753d37eadcb46970d55710eeed4f0/navix/environments/memory.py) | 405 | 405 | Use the fixed-length map. A full symbolic training view is a different information condition from the partial task. |
| [Unlock](https://github.com/epignatelli/navix/blob/d69e51506e2753d37eadcb46970d55710eeed4f0/navix/environments/unlock.py) | 288 | 264 | Both require opening a door. The two-room time horizons differ. |
| [Fetch 8 N3](https://github.com/epignatelli/navix/blob/d69e51506e2753d37eadcb46970d55710eeed4f0/navix/environments/fetch.py) | 320 | 256 | Mission arguments matter. Flattening stock symbols does not reproduce the native mission input. |
| [PutNear 6 N2](https://github.com/epignatelli/navix/blob/d69e51506e2753d37eadcb46970d55710eeed4f0/navix/environments/put_near.py) | 30 | 144 | The short placement deadline matters. |
| [RedBlueDoors 8](https://github.com/epignatelli/navix/blob/d69e51506e2753d37eadcb46970d55710eeed4f0/navix/environments/red_blue_doors.py) | 1280 | 256 | Farama uses a 16 by 8 board. Stock places both doors on the same dividing wall of an 8 by 8 board. |
| [ObstructedMaze 1Dlhb](https://github.com/epignatelli/navix/blob/d69e51506e2753d37eadcb46970d55710eeed4f0/navix/environments/obstructed_maze.py) | 288 | 288 | Choose the blocked version with the key in a box. No claim of JAX generator equivalence. |

This is a source-level comparison. Discrete parity testing was against
Farama. We do not claim that a Farama policy can be evaluated against a
stock NAVIX task without changing the problem.

## Reproduction

The [current package list](requirements-macos.txt) updates five dependencies in the
comparison environment. The [original pins](https://github.com/New1Direction/metalpuffer/blob/f1acc479925a5ecb22567bdd108da1570930d9bd/bench/learners/navix_compare/requirements-macos.txt)
document the environment behind the historical results. Record the package list with
each new run. Both observation modes passed the six-task replay and gradient checks
on Apple silicon after the update. Those checks do not establish matching training times.

Use a clean CPython 3.13 environment, Apple command line tools, a Metal
device and the pinned upstream checkout including its assets directory.
The research environment is isolated from production training. The CPU
worker can also run on Linux. Adapt the JAX installation for a different
platform and preserve its full package versions with the results.
`WANDB_MODE=disabled` keeps runs offline.

```bash
D=$(mktemp -d)
A=bench/learners/navix_compare
git clone https://github.com/epignatelli/navix.git "$D/navix"
git -C "$D/navix" checkout d69e51506e2753d37eadcb46970d55710eeed4f0
python3.13 -m venv "$D/python"
source "$D/python/bin/activate"
python -m pip install -r "$A/requirements-macos.txt"
export PYTHONPATH="$D/navix" JAX_PLATFORMS=cpu WANDB_MODE=disabled
export MPLBACKEND=Agg MPLCONFIGDIR="$D/mpl"
make metalpuffer
bash "$A/build.sh"
clang++ -O2 -std=c++20 -fobjc-arc bench/head_to_head/native/power.mm \
    -framework Foundation -framework IOKit -o "$D/power"
mkdir -p bench/head_to_head/build
cp "$D/power" bench/head_to_head/build/power
python "$A/verify.py" > "$D/diagnostics.jsonl"
python "$A/launch.py" pilot "$D/pilot" --power
python "$A/analyze.py" "$D/pilot" --replay
python "$A/launch.py" study "$D/study" --power
python "$A/analyze.py" "$D/study" --replay --json "$D/study.json"
```

For only the JAX side, build the CPU bridge, then pass
`--engines matched stock` to the launcher and `--partial` to the
analysis. Do not enable PSTR on other hardware. To time the accelerator
resident stock code without importing Metal, select `--engines stock`
and set `JAX_PLATFORMS` to the actual installed backend. On another
device, retain the new hardware provenance. Never replace a missing
GPU measurement with a CPU estimate.

Each job writes the exact command, per-learner counts, elapsed intervals,
sensor samples and a checksum of the compressed NumPy array archive.
`STORE` in a command is a fresh temporary export location, removed once
the values have been recorded. Unpack the stock mask with
`numpy.unpackbits(done_bits).reshape(mask_shape)`. The four axes are
learner, rollout, time and environment. The matched archive includes
`weights`, `seeds` and the independent matrices `reward`, `steps` and
`flags` (termination bit 0, truncation bit 1). A process failure leaves
a JSON failure record and makes the suite exit nonzero. An audit with
`--replay` also replays every scored game.

The NAVIX source stays in its own checkout under its [upstream
license](../../../envs/minigrid/licenses/Apache-2.0.txt). See the
[notice](../../../envs/minigrid/licenses/NAVIX.txt).

## Additional controls

The [initial comparison](RESULTS.md) uses generic partial-view policies.
[The follow-up](../controls/RESULTS.md) gives both agents the same
full-board features, trainable interaction priors where specified and
a smaller MLP. Its [protocol](../controls/PLAN.md) uses disjoint
training seeds, measures each initialization, and leaves the first
comparison intact. See [sustained trials](../controls/SUSTAINED.md)
for the original full-length partial-view and stock workloads.
