# Stage 2 acceptance protocol

Stage 1 passed in `bd2eeaf`. This protocol is fixed before the first walking
trial. Use **one** frozen deterministic policy, one average body and five
evaluation seeds. Evaluate 20 distinct starts per seed on the Metal device,
then replay the same initial conditions in MuJoCo 4.2.0. The two engines
evolve independently. Use the same observations, controller, actor weights,
motor limits and policy frequency. No recorded action playback, retraining,
reset, external support, root actuation or nudging during evaluation.

## Trials and score

* Seed groups are 104729, 130363, 155921, 181081 and 206369. Hold them out of
  training and checkpoint selection. Trial index determines the independent
  PCG stream and alternates the leading leg. Each starts from rest plus
  uniform noise in base roll, pitch and yaw (±0.03 rad), joint angles
  (±0.015 rad), base linear velocities (±0.08 m/s), and angular and joint
  velocities (±0.1 rad/s). Place the lowest capsule 2 mm above the floor.
* Evaluate 1,000 control intervals at 50 Hz for **20 seconds**, each with
  ten 2 ms physics steps. At every physics step require finite state,
  pelvis height in [0.60, 1.12] m, torso up dot world up ≥ cos(45°), and
  no load-bearing contact of any capsule other than a foot. Any simulation
  error or early termination is a failure.
* Standing still, sliding and hopping do not qualify. Require ≥8 m net
  forward progress with ≥1.2 m in each 5 s quarter, at least 20 alternating
  foot landings and ground support for ≥90% of control intervals. A loaded
  foot carries at least 5% of body weight on average over an interval.
  Count a landing only after that entire foot cleared 2 cm and moved ≥10 cm
  forward from the previous stance. Count alternating sides only. Measure
  displacement from the initial position, including startup time.
* Report both survival and walking. A walk must satisfy **all** requirements
  above. Require at least 18/20 walks in **each** of the five seed groups on
  **each** engine (at least 90/100 per engine). No averaging away a bad
  seed. Also report results for the zero-residual control on separate
  development starts so the contribution of training can be checked.

Use different seeds for the training curve and development diagnostics.
Record failed attempts, including crashes, poor survival and transfer failures.
Stop after three distinct failure modes in the stage, even if there is time
to continue. Do not change these conditions based on results.

The command `make check-walk` must exit 0 with final line `STAGE 2 PASS`.
The permanent record includes the evaluation policy digest, per-episode
outcomes and per-seed aggregates. Stop after stage 2.
