# MetalHuman

MetalHuman adds articulated 3D capsules to MetalPuffer. The solver runs in both
Apple Metal and native C++. MuJoCo supplies an independent reference. It is
never called from the solver. This directory has its own optional test
dependencies. The MiniGrid demo is unchanged.

## Reproduce the physical checks

Use an Apple silicon Mac with Command Line Tools and Python 3.13. Close other
GPU compute jobs before collecting results. From the checkout root, run

```sh
cd examples/metalhuman
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
make check-physics PYTHON=.venv/bin/python
```

The [protocol](STAGE1.md) fixes the error limits and initial conditions.
The command builds the CPU reference client and compiles the Metal kernel
at runtime. It exits unsuccessfully on a failed comparison or unavailable
Metal device. Full substep records are written to `build/cpu.csv` and
`build/metal.csv`. Each row contains fixture number (drop, swing, slide,
motor starting at 0), one-based step, base position and velocity (XYZ),
up to three joint angles and rates, and normal impulse. `build/physics.json`
contains the measured values, thresholds and individual decisions.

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
  Contact uses both end spheres with a surface lever arm and an accumulated
  2D friction impulse bounded by the normal impulse times the coefficient
  of friction. Stops and contacts act through the same inverse mass.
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
