# MetalHuman failure log

## Stage 1, attempt 1 · 2026-12-22 07:23 UTC

**Slide velocity at 0.2 s**, one failure mode reproduced on both CPU and
Metal. [Console](stage1-attempt1.txt) · [All checks](stage1-attempt1.json).
Timeout did not occur. `make check-physics` exited 2.

The custom solver predicted 0.920913 m/s after 100 steps. The independent
reference gave 1.050295 m/s. The error of 0.129383 m/s exceeded the
predeclared 0.08 m/s. The largest horizontal position error was 0.014726 m
and end distances were within 0.000002 m.

The initial solver projects the normal separately, then caps slip friction.
Its first normal impulse was 0.05886 Ns, matching the weight over one step.
MuJoCo used an elliptic cone with coupled normal and tangent response. At
the initially horizontal, exactly grazing contact, its geometric computation
reported one endpoint at a gap of −6.25e-17 m. Its first impulse was
1.134714 Ns and the second brought vertical speed to 0.70526 m/s. It was
airborne for steps 3 through 58. The disagreement is time-dependent and
cannot be assessed by comparing only final stopping distance.

The repair uses a regularized, coupled normal/tangential contact solve
for **all** capsules. The trial state, friction, integration step, MuJoCo
settings and numerical limits are unchanged. The solver now operates at
the midpoint of the two surfaces. Exactly grazing collinear contacts
use the lexicographically greater endpoint first when equally deep, then
both endpoints once both penetrate. This deterministic convention matters
at a discontinuity. Reversing the axis of an unoriented capsule leaves it
unchanged. MuJoCo's choice at exact tangency can depend on roundoff.

**Resolved in the solver.** The [focused recheck](stage1-slide-recheck.txt)
and then [full run](stage1.txt) passed after the change. Reversing the two
capsule endpoints in a separate CPU slide diagnostic left all 300 position,
velocity and normal impulse samples unchanged. AddressSanitizer and
UndefinedBehaviorSanitizer reported no errors there.

## Stage 2, development · 2026-12-22 UTC

* The zero-residual stride prior fell on all 20 development starts in each
  engine, with median duration 1.14 s on the host solver and 1.12 s on
  MuJoCo. All crossed the tilt limit. See [host](control-cpu.csv) and
  [MuJoCo](control-mujoco.csv).
* At 09:31 UTC a separate GPU job started during setup of a native Metal
  PPO smoke run. The launcher suspended the smoke run and we terminated
  it before it produced any checkpoint or training results. There was no
  test timeout. No result from this launch is used. To avoid more GPU
  contention the training run used only the CPU implementation.
* [Training](training.csv) includes all 100 PPO updates. Of 5,062 completed
  exploratory episodes, 4,490 ended on torso tilt, 340 on pelvis height
  and 232 ran to the time limit. No invalid states or non-foot touchdowns
  were recorded. These stochastic training episodes include the untrained
  policy and are separate from the frozen-policy test.
* Development controls used seed 8801, never a held-out evaluation seed.
  In the [development summary](development.json), the deterministic actor
  after updates 1, 25 and 50 still fell. The median at update 50 was 10.04 s.
  Updates 75 and 100 walked in all 20 host starts. The final update walked
  in 20/20 independent MuJoCo development starts. We froze update 100
  before the held-out comparison.

During the preflight of the score tests, an ad hoc negative-control script
passed a row with an already computed string label to the numeric classifier.
It raised a TypeError before scoring. The corrected [unit test](../test_protocol.py)
starts with the raw CSV fields, as the evaluator does. The classifier and
bounds are unchanged. This was a script error, independent of both simulators.

## Stage 2, excluded evaluation · 2026-12-22 10:57 UTC

The [first held-out evaluation](stage2-excluded.txt) passed all walking
criteria. The GPU isolation guard returned 78 because another session
started a MiniGrid run at 10:57:13 UTC. The Metal output file closed at
10:57:14. We excluded this run. The guard previously allowed a short gap
between two jobs to trigger the evaluation. For the isolated repeat it
requires 25 continuous seconds of idle observations and checks processes
throughout the run at 0.2 s intervals. All seeds, thresholds, dynamics,
inference code and policy weights were kept fixed. There was no timeout.

**Isolated repeat accepted.** At 11:47 UTC the [complete run](stage2.txt)
finished with no competing GPU job detected. The aggregate JSON, both
per-trial CSVs and both stride CSVs were byte-identical to the excluded run.
