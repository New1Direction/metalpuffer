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
