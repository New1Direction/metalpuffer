# Stage 1 acceptance protocol

Written before measuring either solver. Distances are metres, time is seconds,
angles are radians and mass is kg. Use a 0.002 s semi-implicit Euler substep
as in [Walker2D](../gpu_walker2d.metal). Gravity is (0,0,-9.81). The plane is
z=0. Compare at identical times after each step, with no time alignment,
smoothing, or dropped trials. Fail on any non-finite sample, a missing
contact, an incomplete trajectory, or any exceeded bound. The C++ and Metal
builds must **each** pass against an independent MuJoCo rollout.

Use uniform-density solid capsules. Specify the same mass and principal inertia
in both solvers. MuJoCo uses elliptic friction, Euler, solref=(0.004,2),
solimp=(0.99,0.99,0.001) on contacts and stops, no restitution setting or
other damping. The time constant is two steps. Small discrepancies on impact
are expected between compliant contact and hard projection.

| Case | Initial conditions | Required errors vs MuJoCo |
|---|---|---|
| Drop | Free, horizontal 3 kg capsule at z=1.25, axis (0.8,0.6,0), cylinder length 0.46, radius 0.075, friction 0.55, at rest. 1 s. | Through 0.45 s max height error ≤ 0.001 and max vertical speed error ≤ 0.01. First ground contact within 0.004 s. Over 1 s max height error ≤ 0.015 and final height error ≤ 0.002. |
| Swing | Pin a 2 kg capsule at its upper endpoint at height 1.2. Cylinder length 0.72, radius 0.05. Rotate the downward link by 0.9 about (0.6,0.8,0) and release from rest for 2 s. | Max joint angle error ≤ 0.01 and max angular speed error ≤ 0.05. Both trajectories must cross vertical at least twice. |
| Slide | Free, horizontal 3 kg capsule at z=0.05, axis (0.8,0.6,0), cylinder length 0.44, radius 0.05, velocity (1.6,1.2,0), friction 0.55. 0.6 s. No guide, external brake or orientation lock. | Max horizontal position error ≤ 0.025 (Euclidean). Speed error at 0.2 s ≤ 0.08. Each solver must travel ≥ 0.30 and stop with horizontal speed ≤ 0.02. |
| Motor and stop | Same pinned capsule as swing, with three successive local X,Y,Z axes. Start straight down. Drive each axis with a clamped PD torque toward (0.7,-0.2,0.15), gains (40,6), torque cap 20 Nm, rotor inertia 0.04 per axis. X range ±0.35, Y and Z ±0.6. 1.5 s. | Each solver must reach the positive X limit within 0.01, overshoot it by at most 0.015, and move Y and Z by at least 0.08 each. Max absolute final joint error vs MuJoCo ≤ 0.015 across all three axes. |

Contact time is the **end** of the first step with a positive normal impulse.
Speed errors use the signed z or hinge velocity for drop and swing. The
horizontal speed in the slide is the norm of the XY velocity. The millimetre
free-flight checks isolate integration, the centimetre contact bounds allow
for solver compliance, and the swing covers more than one period. A frictionless
slide or a motionless link cannot pass.

Run from this directory with `make check-physics` in a Python environment
with the pinned reference packages. The required last line is
`STAGE 1 PASS`. Keep failures and their diagnostics with the results.
Stop on three different failure modes in this stage. No walking work starts
before both physical backends pass.

## Additional assembly check

Before using the floating base for an articulated character, check the
instantaneous generalized accelerations of a suspended asymmetric, branched
four-capsule tree with nonzero base and joint velocities. Use MuJoCo
`mj_forward` and the C++ sparse factorization, with identical geometry, angles,
velocities, motor torques and rotor inertia. The maximum component error must
be at most 0.0005 m/s² or rad/s² as applicable. No integration or contact
is involved. This is a separate check of inertial coupling, gyroscopic terms
and indexing, added before measuring accelerations.
