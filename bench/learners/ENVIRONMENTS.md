# MiniGrid reference and differential checks

Additional raw data is omitted. See the [evidence guide](EVIDENCE.md).

The registry in [grid.h](../../envs/minigrid/grid.h) is the source of
truth for task index, CLI suffix, Farama ID, dimensions, time limit,
action count and wall visibility. The IDs use the prefix `MiniGrid-` and
suffix `-v0`. Each name selects a concrete published variant. For example
the maze is 1Dlhb with a blocking ball, hidden key, locked door and target
ball. The crossing is S9N1 with a solid wall. There is no reward shaping.

The native step API rejects invalid actions and stepping past episode end.
Callers reset explicitly using unsigned integer seeds. The environment
stream reproduces NumPy PCG64. Oversized rejection loops fail with an
error instead of hanging a GPU. A moving obstacle may stay in place after
101 attempts under the upstream rule. The public state separates a
collision (−1), a win (1 − 0.9 × elapsed/limit) and zero reward. Step-limit
truncation and termination are independent. Rewards are computed in
double once per possible winning step and rounded once when read by the
FP32 policy. A reset consumes no decision.

## Observations

Symbols store object, color and state in bits 0–3, 4–6 and 7–8.
The public interface strips box contents. Boards in memory use
`x + width*y`. Gym indexes its symbolic arrays as `image[x,y,channel]`.
Full observations replace the agent cell with its pose. First-person
observations have a 7×7 view, agent at (3,6), the carried object or
empty at that location, a compass, and zeros behind occluders. Mission
parameters carry object and color arguments and the selected Fetch
wording. Absolute coordinates of secret targets stay in the game.
The RGB interfaces render 8 px per tile, HWC, with field-of-view
highlighting. The CPU atlas and Metal expansion avoid shader-dependent
roundoff in antialiasing. See [credits](../../envs/minigrid/NOTICE.md).

## Independent audit on the M4

The unmodified Python implementation ran 1,000,000 uniformly random
legal decisions for **each** of the 16 registrations. There were 250,296
seeded resets, counted separately. Each event matched both a native
C++ and a Metal replay. The two native builds share headers. Python is
the independent implementation. The comparison includes every board
cell, inventory and hidden object, agent pose, mission parameters, all
49 visible or occluded cells, task state, PCG64 state, terminations,
truncations, reward type and all 32 bits of the returned float. Each
lane begins with a reset and can end mid-episode. The trace digest
includes reset events and padding. See [raw results](raw/parity.jsonl).

[Directed cases](raw/edges.jsonl) add 24 trajectories and 560 frame
comparisons per backend, including both camera modes at four orientations
and four seeds per task. All frame bytes agreed. Random actions had zero
ObstructedMaze successes. A separate directed case solves it in 42 actions.
One initial MultiRoom **test fixture** at seed 55 expected success from
actions [2,5,2,2]. All implementations returned a live state. The agent
starts facing south. The corrected route [0,5,2,2] turns east first.
The raw file joins the completed prefix and the corrected suffix.
There was no environment edit for this failure.

Run from the repository root on macOS with Python 3.13. The optional
`--cpu-only` switch omits Metal for development on other systems.

```bash
D=$(mktemp -d)
git clone https://github.com/Farama-Foundation/Minigrid.git "$D/upstream"
git -C "$D/upstream" checkout 08893dfd47d358fe3395bd4fd3009bb40694828f
python3.13 -m venv "$D/venv"
"$D/venv/bin/python" -m pip install numpy==2.5.5 gymnasium==1.4.0 pygame-ce==2.5.8
bash bench/learners/reference/build.sh
export PYTHONPATH="$D/upstream"
"$D/venv/bin/python" bench/learners/reference/differential.py --jobs 5 --out "$D/parity.jsonl"
"$D/venv/bin/python" bench/learners/reference/edges.py --out "$D/edges.jsonl"
```

A different number of workers changes completion order and elapsed
seconds. Compare by task and trace digest. Do not infer equivalence to
JAX/NAVIX from these Farama tests.

## Inputs actually used by training

With the same Python environment, run `python bench/learners/tests/camera.py`.
This reads the Metal activation buffer after one full rollout. It replays
the recorded actions in the original Python games and computes the policy
inputs from the public view and mission. Across full and first-person
views, three encoders and 16 tasks, the [96 comparisons](raw/camera.jsonl)
covered 27,648 decisions and their bootstrap observations. The largest
absolute feature difference was zero. This also checks the reward,
termination, truncation and first-frame flags in the PPO tape. Memory
defaults to first-person unless an explicit view is selected.

Run `python bench/learners/tests/pixels.py` for both RGB views at both
precisions. It captures the exact tensor consumed by the Metal policy,
independently pools unmodified Farama frames by 8×8 tile and verifies
the mission and orientation features alongside the color channels.
[All 64 cases](raw/pixels.jsonl) had zero observed maximum absolute
error over 4,352 frames, including the bootstrap after 4,096 decisions.
This distinguishes raw camera fidelity from the tile pooling used by
the policy. To compare all fresh environment traces with the archived
digests run `python bench/learners/tests/traces.py "$D"` after the two
differential commands above.

## Independent policy and action checks

Run `python bench/learners/tests/trace_eval.py` with the same Farama
checkout. The eval-only `--trace-eval --jsonl` mode records each
sampled action, reset key, both end flags, reward, inventory and
terminal pose directly from the GPU. The replay
checked 1,824 games, 476,285 actions and 1,137 timeouts across the
registry. This includes restored policies and 912 uniform games using
seeds with both low and high bits set. The independent draw
implementation matched every one of the 257,724 uniform actions.

Run `python bench/learners/tests/public_policy.py` for the second
[controller](reference/policy.py). It reads just the public mission
text, direction and image. It uses the ordinary Python first-person
observations on Memory and the official FullyObsWrapper elsewhere.
On 10,240 development decisions all half
precision feature vectors, rewards and reset markers agreed with
the Metal training tapes. The maximum absolute action probability
difference from the Metal head was 5.992 × 10⁻⁷, within the 0.002
limit. Against the separate batched float64 fixture the maximum was
zero. The tests include actual mission parsing, item memory and the
recurrent state. This is a check of initial policies, separate from
the evaluation of trained parameters.
