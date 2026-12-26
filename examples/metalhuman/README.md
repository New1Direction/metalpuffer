# MetalHuman

MetalHuman adds articulated 3D capsules to MetalPuffer. The solver runs in both
Apple Metal and native C++. MuJoCo supplies an independent reference. It is
never called from the solver. For faces, see [the people demo](people/README.md):
1,000 synthetic heads from Google's GNM model, live on Metal. This directory has its own optional test
dependencies. The MiniGrid demo is unchanged.

## Walking results

**One frozen policy walked for 20 seconds in every held-out trial.** Each
of the five seeds contributed 20 trials per engine. Each engine simulated
the same starts independently on a base Apple M4 (10 GPU cores, 16 GB).
Training used the CPU. The Metal test ran physics on the GPU and used the
same host inference runtime as MuJoCo. The [accepted test](results/stage2.txt)
on 2026-12-22 at 11:47 UTC detected no other GPU compute job.

| Engine | Up for 20 s | Passed walking criteria | Median distance | Median alternating landings |
|---|---:|---:|---:|---:|
| [Metal](results/walk-metal.csv) | 100/100 | 100/100 | 14.96 m | 41 |
| [MuJoCo 4.2.0](results/walk-mujoco.csv) | 100/100 | 100/100 | 15.25 m | 41 |

The [per-seed summary](results/walk.json) uses the [predeclared test](STAGE2.md)
and the [frozen actor digest](results/walk.sha256). The slowest five-second
segment across all trials still covered 3.03 m. Both feet were unloaded for
at most one 20 ms interval per trial. The comparison tests one body on
level ground with small initial perturbations. Five evaluation seeds do
not represent five independent training runs.

![Measured sagittal capsule poses and left and right foot clearance and load traces for one stride](results/stride.svg)

The figure shows the first held-out trial from 4.80 through 5.76 seconds.
Each pose uses the simulated capsule endpoints and radii. The plotted
samples come from [Metal](results/stride-metal.csv) and
[MuJoCo](results/stride-mujoco.csv). Small negative clearances reflect
contact compliance. See the [failure log](results/FAILURES.md) for the
initial slide mismatch, early falls and the evaluation excluded due to
overlapping GPU work.

## Watch it learn

![Five metal mannequins on a running track fall over, wobble, then walk while a chart shows each attempt lasting longer](../../assets/metalhuman-demo.gif)

The clip shows four moments of one run at normal speed. Recording it slowed
that run to about 75 seconds. A walker turns turquoise after 20 seconds on
its feet. The stepping rhythm is built in. Training learns the corrections
that keep the body upright.

Run `make demo-walk` in the checkout root. Press **Space** for new attempts and
**Esc** to close the window, which also stops the training. It needs only the
Command Line Tools. The engine trains on the GPU with `walk.metal` while a window plays
the policy it exported last. The window steps the same solver on the CPU,
without exploration noise, so a walker in it does better than the average
training episode. A walker that stays up keeps the policy it started with.

Drawing leaves the result alone: seed 7 gives the same weights with and
without the window. `make -C examples/metalhuman train-metal` runs the same
training without a window. After a fall the motors go limp. Limbs do not
collide with each other, so a fallen body can overlap itself.

The metal figure is only a skin. Each part moves with its physics body, and
the physics still sees 15 capsules. Its hands reach a little further than the
capsules do. The figure is the mannequin from
[Quaternius' Universal Animation Library](https://quaternius.itch.io/universal-animation-library)
(CC0), fitted to these bones by `mannequin.py`.

This recipe is separate from the frozen policy above. On a base M3 MacBook
Air it takes 4.19M steps and about 52 seconds, or about a minute with the
window on screen. The PyTorch recipe below needs 0.82M steps and about 26
seconds on the same Mac.

## Reproduce the checks

Use an Apple silicon Mac with Command Line Tools and Python 3.13. Close other
GPU compute jobs before collecting results. From the checkout root, run

```sh
cd examples/metalhuman
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
make check-physics
make check-plugins
make check-score
make check-walk
```

The [failure log](results/FAILURES.md) records earlier attempts.
The [protocol](STAGE1.md) fixes the error limits and initial conditions.
The physics command builds the host solver and compiles the Metal kernel
at runtime. It exits unsuccessfully on a failed comparison or unavailable
Metal device. Full substep records are written to `build/cpu.csv` and
`build/metal.csv`. Each row contains fixture number (drop, swing, slide,
motor starting at 0), one-based step, base position and velocity (XYZ),
up to three joint angles and rates, and normal impulse. `build/physics.json`
contains the measured values, thresholds and individual decisions.

The plugin smoke test loads `walk.cpp` via the CPU ABI and `walk.metal`
through the actual MetalPuffer shader loader. It compares four resets and
one zero-action interval. The scoring unit tests include stationary, falling,
sliding and incomplete records. The [walking check](STAGE2.md) reads the
[frozen actor](results/walk.mpw), checks its SHA-256, and runs a fresh
closed-loop test in each engine. Expect `STAGE 2 PASS` only if every
seed group clears both survival and walking criteria. The raw records,
aggregate JSON and static stride samples go to `build/`. Run
`.venv/bin/python plot_stride.py` to rebuild the stride figure.

## Average body and controller

The fixed model is 1.708 m tall in neutral stance and weighs 70 kg.
It has a free root, 11 links, 15 capsule shapes and 16 motor axes.
The hips have three axes each. Knees, shoulders and elbows have one each
and ankles have two. Paired sole capsules give each foot width. Pelvis,
trunk and head are rigidly connected. [The generated MJCF](results/metalhuman.xml)
describes the same geometry. The evaluator supplies the initial free pose,
joint angles, velocities and motor torques at runtime.

The GNM preview's zero-identity skeleton informed the rounded 0.411 m
thigh, 0.390 m shin, 0.193 m hip spacing and 0.352 m shoulder spacing.
The masses, radii, rotor inertias, gains, strength limits and sole shapes
are design choices for this simplified human. They have no claim to
individual biomechanical accuracy.

[The controller](../../shaders/metalhuman.h) uses a fixed 0.96 s stride
prior to set nominal joint angles. A shared neural policy learns closed-loop
angle corrections. It sees 88 values including body orientation and velocity,
joint state, previous filtered actions, phase, foot velocities, load,
clearance and eight fixed measurements. Side-specific signals are reflected
and exchanged at half strides so the network sees the intended stance leg
first. It controls 16 bounded targets at 50 Hz. Proportional-derivative motors
apply limited torques at 500 Hz. The root is never actuated. There are no
position overrides or external stabilizing forces. With the neural corrections
disabled, all 20 development starts in each of the host solver and MuJoCo
fell within 1.28 s.

## Reproduce training

From this directory after the setup above, run

```sh
.venv/bin/python -m pip install -r requirements-train.txt
make train
.venv/bin/python check_walk.py build/ppo/actor-00100.mpw --dev cpu
.venv/bin/python check_walk.py build/ppo/actor-00100.mpw --dev mujoco
```

The recorded run used Python 3.13, PyTorch 2.16.0 on the M4 CPU and the
native host build of the shared physics. The GPU is needed for the Metal
test. Training uses 64 parallel replicas of **one body and one policy**.
Training seed 7, development seed 8801 and the five test seeds are disjoint.
The training script writes `build/ppo/` and refuses to overwrite an existing
checkpoint. Set a new `--out` directory for a separate run or resume an
interrupted run with `train.py --resume --updates 100`.

[The PPO implementation](train.py) uses the discount, GAE, clip,
minibatch, epoch, horizon and KL settings in the sources below. Changes
include separate actor and critic networks, three 128-unit SiLU layers,
initial log standard deviation −0.8, a 1e-3 critic learning rate and a
0.1 reward scale on top of the environment reward. The training objective
rewards forward motion, upright posture, alternate support and clearance
and penalizes control effort. The actor exports to the repository's MPW v3
inference format with frozen observation normalization. The training-only
critic is omitted and its unused inference head is zero. Every export is
compared to [the C11 runtime](../../runtime/puffernet.h) on 64 observations.
Both evaluation engines run this runtime with deterministic actions.
No optimizer, critic or PyTorch installation is required to test the actor.

The native trainer can also load `--env-metal examples/metalhuman/walk.metal`
or, after `make -C examples/metalhuman trainer`, the host plugin
`--env-lib examples/metalhuman/build/walk.dylib`. Those alternate training
paths have different optimizer and rollout details. The reported walking
results use the frozen MPW above. The dashboard, multiple morphologies,
running, skins and throughput experiments are outside this stage.

## Solver

[The shared header](../../shaders/xpbd3.h) builds on the shape convention,
rotation math, small substeps and Coulomb projection in
[xpbd.h](../../shaders/xpbd.h). Coordinates use metres and radians with
Z pointing up. The header can be included by an `--env-metal` plugin using
`#include "xpbd3.h"`. [The fixtures](physics_cases.h) use the same shader
header loader as the trainer.

* Call `x3init` once. The root is either a six-degree-of-freedom floating
  base or a fixed support. Add a child with `x3link`, then its local axes
  using `x3axis`. Three successive hinges at one anchor give three rotational
  degrees of freedom with independent stops. Add one or more solid capsules
  per link using `x3capsule`.
* Start with zeroed state and `s.rot = x3identity()`. The base linear and
  angular velocities are in world coordinates. Joint indices start at 6.
  Motor inputs are torques in Nm, with equal and opposite internal action
  implicit in relative coordinates. The base receives no motor commands.
* Each step computes the configuration-dependent mass matrix, gravity and
  angular velocity terms. Eliminating the leaf joints first preserves
  the tree sparsity. Reduced coordinates keep the joint anchors coincident.
  The [elliptic cone model](https://mujoco.readthedocs.io/en/stable/computation/index.html)
  couples normal and sliding impulses. Tangential impulse magnitude is
  bounded by the normal impulse times the friction coefficient. A projected
  iteration computes contact impulses using the same inverse mass as the
  joint stops. Constant impedance is configurable. The regularization uses
  the capsule mass as an approximation to articulated contact mass.
* The solver covers capsule-to-plane contact. There is no inter-body
  collision detection. The arrays are bounded for Metal thread storage.
  Invalid models, degenerate inertia, capacity overflow and excessively
  large velocity updates return failure. Callers must check the return value.

## Sources checked on 2026-12-22

* The [Humanoid-v5](https://github.com/Denys88/rl_games/blob/524b2582737c4936f9234aae7d7652d4336ce05f/rl_games/configs/mujoco/humanoid.yaml)
  and [HumanoidWalk](https://github.com/Denys88/rl_games/blob/524b2582737c4936f9234aae7d7652d4336ce05f/rl_games/configs/dm_control/humanoid_walk.yaml)
  PPO recipes in rl_games share a discount of 0.99, GAE lambda 0.95,
  ratio clip 0.2, normalized advantages, 3e-4 initial learning rate,
  adaptive KL target 0.008, gradient norm 1 and five epochs over rollouts
  of 64 actors × 128 steps. The two configs differ on value bootstrapping,
  value clipping and reward scaling.
* Google published the [GNM Body preview](https://github.com/google/GNM/blob/69a73d4e70c0daacdb2af9e71cc8e52260868781/gnm/shape/README_BODY.md)
  on [December 21](https://github.com/google/GNM/blob/69a73d4e70c0daacdb2af9e71cc8e52260868781/README.md).
  The [v4_0 archive](https://huggingface.co/google/gnm-v4/blob/main/v4_0/gnm_body.npz)
  downloaded successfully. It has 78,725,750 bytes and SHA-256
  `262c7a3ff1a3b28926b3b251324a58c465eace7a8d1950c9da28f41db3556353`.
  Its triangle array has 74,000 rows and its skeletal scale mapping is
  61 × 61. The preview lacks trained pose correctives. These are geometric
  parameters. Mass, strength and contact dynamics require separate modeling.
  No GNM weights are bundled or required here.

## Stage 1 results

The [full run](results/stage1.txt) passed on 2026-12-22 at 09:23 UTC on
an Apple M4 with 10 GPU cores, 16 GB and macOS 26.5.1. Both the focused slide
recheck and the final check ran with no other GPU compute job detected.
The [machine-readable report](results/stage1.json) contains all metrics for
MuJoCo 4.2.0. Selected maximum absolute errors follow.

| Metric | CPU | Metal | Limit |
|---|---:|---:|---:|
| Height through impact, m | 1.93e-6 | 2.53e-6 | 0.015 |
| Swing angle, rad | 2.44e-7 | 4.41e-7 | 0.01 |
| Slide speed at 0.2 s, m/s | 8.12e-6 | 7.79e-6 | 0.08 |
| Final motor angles, rad | 1.84e-5 | 1.84e-5 | 0.015 |

These figures cover the declared fixtures. A full articulated walker can
accumulate much larger contact differences over many steps.
