# MetalPuffer Drive

Pause a simulated car one second before it hits a stopped vehicle, then run 10,000
different futures from that exact instant on the GPU. The paused timeline is not touched.

```sh
make drive-test
make drive-demo
make drive-bench

./metalpuffer drive inspect --scene stopped-lead-traffic --seed 31 --controller scripted --out runs/drive/mine
./metalpuffer drive inspect --root runs/drive/mine/root.bin --out runs/drive/again
```

- `make drive-test` runs every check, including the external oracle. It takes a minute or two.
- `make drive-demo` runs three decisions, each with a replay page, and opens one.
- `make drive-bench` is a short warm benchmark with raw samples.

`inspect` writes `root.bin`, `branches.csv` (one row per future), `summary.json` and
`replay.html`. Scenes are `open`, `stopped-lead` and `stopped-lead-traffic`.

This is a synthetic research environment. It is not a model of a real vehicle, and a
future that survives three simulated seconds is not a safety result.

## Train a maneuver policy

Run `make drive-ppo` on Apple silicon to train an MLP with MetalPuffer's PPO
trainer and replay one decision. Open `runs/drive/plan/replay.html` in a
browser. To run the stages separately from the project root, use

```sh
make metalpuffer
./metalpuffer drive train --iterations 64 --seed 42 --out runs/drive/train
./metalpuffer drive plan --policy runs/drive/train/policy.mpw --proposals 6 --seed 202 --back 6 --out runs/drive/plan
```

`drive train` writes `policy.ckpt`, `policy.mpw` and `train.jsonl`. A training
step is one decision at the pause. The policy sees the relative positions,
speeds and accelerations of the moving cars and estimates of the front and
rear gaps under constant velocity. Its discrete choices include braking,
coasting and left turns with several braking strengths. Each command lasts
four ticks. A scripted driver then takes over for the rest of the horizon.
The road is straight and the obstacle is always in the right lane.

The [PPO environment](../../examples/gpu_drive_ppo.metal) runs independent
decisions in parallel on Metal. Each thread tests its sampled action against
the same 25 possible responses of the closest driver in the next lane.
One response keeps that driver's behavior unchanged. The other responses vary
preferred speed and following time. All copies retain the actual queued
accelerations, positions, speeds and noise stream at the pause.

PPO receives the reward of its own sample. A goal and progress earn credit.
Stopping and close passes cost points. Any crash or road departure across
the response set costs more than the maximum progress and goal bonuses.
The failure fraction adds a further penalty. Check `failure_rate`, `goal_rate`,
`hardness` and `replay_rate` in the training log. A lower collision rate can
also mean the policy has learned to stop.

### How the curriculum changes

Each environment keeps a [small queue](../../shaders/drive_curriculum.h)
of difficult scenes on the GPU. A maneuver that works in some responses
and fails in others gets highest priority. Changes in goal completion,
consistent failures and near misses also qualify. Every fourth decision
revisits the hardest available scene. The rest draw fresh traffic. When
the queue is empty, every draw is fresh.

The queue stores the scene seed and the starting offset of adjacent traffic.
It rebuilds the approach and lets the current policy sample a fresh action.
Priorities decay and a replay must earn its way back into the queue at a
lower priority. The queue lasts for one training run. Checkpoints save the
policy weights, and starting a new run starts a new queue.

### How to inspect a decision

`drive plan` runs one PufferNet forward pass on the host and takes the top
`--proposals` distinct actions by logit (1 to 24). It appends full braking
and coasting when absent. Metal runs the action × response batch and ranks
the groups by fewest failures, highest summed Drive score and then proposal
order. Only after selection does it test the winner on 16 unseen combinations
between the planning values. These outcomes never enter training or selection.

- Use `--back` from 0 to 12 metres to move traffic in the adjacent lane
  back before the approach. Try the same seed with 0, 6 and 10. Use a
  separate `--out` folder for each result. The planner reserves seeds
  0 through 2147483647 for evaluation. Training scenes use the upper half.
- In `replay.html`, rows follow PPO rank, followed by any extra fallbacks.
  Columns show traffic responses. Column zero keeps the original traffic.
  Click a cell to follow the recorded path. The page shows the other
  cars from a CPU reconstruction when the event and step count match
  and the ego position agrees within a centimetre at every tick.
- `summary.json` gives the action IDs, logits, fallbacks, outcomes and
  chosen candidate. `branches.csv` separates planning and held-out rows.
  Pass `root.bin` to `drive inspect --root` for the original lattice search.
- The [original Drive plugin](../../examples/gpu_drive.metal) still accepts
  continuous controls. Its checkpoints have a different action space.
  For custom PPO settings, use `--env-metal examples/gpu_drive_ppo.metal`
  with `--arch mlp` and `--export-infer` to an `.mpw` file.

This is an experiment in the [traffic response scenarios](../../bench/drive/responses/RESULTS.md).
The responses are synthetic and equally weighted. They do not estimate
real-world risk. `runs/drive/` is ignored by Git.

## How branching works

`shaders/futures.h` owns the fan-out and `src/futures/futures.hpp` owns the buffers. They
know nothing about driving. An environment supplies one `Sim` type with six short
functions and one `FUTURES_KERNELS(name, Sim)` line. Two environments use it today: the
driving world and the oracle's 1-D braking world. So the oracle tests the same fan-out,
ID mapping, early exit, result buffers and selection that the driving futures use.

- One GPU thread owns one whole world. It copies the root, runs up to 60 ticks and stops at
  its first event. The root is bound read-only and the live world is never bound at all.
- `id = candidate * scenarios + scenario`. Results are stored by ID, so shuffled or padded
  dispatches give the same bytes.
- Every batch confirms that each ID was written exactly once and that guard regions are intact.
  Rows are blanked first, so a missing write cannot pass for an earlier answer.
- Groups are ranked by fewest failures, then highest integer score, then lowest ID.

The policy proposes its initial maneuver once. Subsequent ticks use the
scripted controller, so each future fits in one GPU thread. Running a
network at every tick would require a different rollout kernel.

## The rules

One tick is 0.05 s. Positions locate the rear axle, and the body centre is 1.35 m ahead.
Bodies are 4.5 by 1.8 m with a 2.7 m wheelbase.

- **Motion** is the exact arc for constant acceleration and wheel angle. A car that stops
  mid-tick stays stopped. Commands map to -8..+3 m/s². The wheel turns at most 0.05 rad per
  tick, up to 0.5 rad or 6 m/s² sideways at the speed the tick starts with, whichever is
  less. There is no tyre model.
- **Traffic** follows the Intelligent Driver Model in its own lane, with a reaction delay of
  0 to 3 ticks and small noise keyed by vehicle and tick. It reacts to what our car does.
  Contacts between two other vehicles are not modelled.
- **Contact** means a separating-axis gap of 0.1 mm or less at any instant in the tick. The
  sweep steps by gap / fastest possible approach, and searches for the closest approach
  when bodies pass within a step. Clearance is the smallest such gap at any instant, found
  to within 0.1 mm and capped at 20 m.
- **Leaving the road** is any corner outside it at the end of a tick, timed back to when it
  crossed. The earliest event in a tick wins. A crash beats leaving the road, which beats the goal.
- **The scripted driver** picks the lane it will be in after 3 s of drift, follows traffic there, and brakes
  fully when stopping needs more than 4 m/s². It ignores a car in its path only if sliding at
  4.5 m/s² would clear it in time.
- **Score** is metres gained, +10 for the goal, up to -5 for passing within 1 m, and
  -0.05 per unit of control change. Failures are ranked before score.

## What the checks establish

- The external oracle accepts all 10,000 rows in both modes, and its winner matches the GPU's.
  It refuses missing, repeated and altered rows.
- 140,000 futures against `reference.c` in single and double precision. Tolerances are 1 cm,
  0.01 m/s, 0.001 rad, 1 mm of clearance and 1 ms. A mismatch is accepted only if double
  precision gives the GPU's whole answer after our car starts up to 20 micrometres, or
  micrometres per second, away. Each one is printed.
- `reference.c` has its own geometry, contact search and motion. It follows the same formulas for
  traffic, the scripted driver, noise and score, and both files have the same author. So it
  catches errors in the GPU code, but not a mistake in those rules.
- The chosen future is recomputed on the host from the rows, including when scores tie and
  when every future fails.
- A parent interrupted by 20 searches and 4 rewinds matches an untouched run byte for byte
  over 160 ticks, across a crash and resets, with and without its own random stream.
- The branch that keeps coasting leaves every vehicle in the parent's exact state at the crash.
- Repeats, shuffled IDs, exact and padded grids, ten batch sizes and a reordered vehicle array give identical bytes.
- The trainer's environment has the right rewards, endings, resets and statistics over 76,800
  steps, with inputs in scale.
- The portable tests exercise response mapping, rewards, hard-case replay,
  inference and selection. On Apple silicon, `make drive-test` also compares
  the PPO environment with the host, trains a short policy and checks its
  planning and held-out outputs.
- The closest approach matches brute force within 0.1 mm on 20,000 random passes.
- Sixteen deliberate bugs are compiled into the shader one at a time, and each is caught.
