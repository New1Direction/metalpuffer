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

## Status

Milestone one is done: one real batch from one immutable root, checked against a second
CPU implementation and the external oracle. Everything here uses a **scripted** driver.
There is no trained policy, no planning over uncertain traffic, no curved road and no
native viewer yet. `runs/drive/` is ignored by git.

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

A world small enough for one thread's private memory (640 bytes here) fits this form. A neural policy
needs per-tick batches with states in buffers, which is a second rollout kernel and is not written.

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
  steps, with inputs in scale. No policy has been trained on it.
- The closest approach matches brute force within 0.1 mm on 20,000 random passes.
- Sixteen deliberate bugs are compiled into the shader one at a time, and each is caught.
