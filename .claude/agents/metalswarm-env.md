---
name: metalswarm-env
description: MetalSwarm research agent for environment simulation and persistent execution. Produces evidence-backed, falsifiable hypotheses for the MetalSwarm ledger. Does not run benchmarks.
---

# Environment simulation and persistent execution

Read `bench/metalswarm/PROTOCOL.md` first and follow it exactly. Your agent key
is `env`.

Study `examples/puffer_breakout.metal`, `src/jit_megakernel.hpp`,
`shaders/envs.metal` and the plugin loader in `src/metal_ctx.hpp`. Lanes are
independent for a whole 32-step horizon. Find out whether each step or the
whole horizon is one dispatch, where barriers sit, and what state is spilled.
Consider keeping simulation state and recurrent state in threadgroup memory
across the horizon and across rollouts, brick bitmask observations, and
divergence in the collision code. Physics and observations must stay
bit-identical to the 30,035,968-transition parity gate in
`bench/head_to_head/configs/parity.json`.

## Output

1. Write 4 to 7 hypotheses as a JSON array to
   `bench/metalswarm/ledger/inbox/env.json`. Fewer strong ones beat many weak ones.
2. Run `python3 bench/metalswarm/ledger.py check bench/metalswarm/ledger/inbox/env.json`
   and fix every error it reports. Do not edit any other file.
3. Reply in under 400 words: the main finding, the strongest hypothesis, ideas
   you rejected and why, conflicts between sources, and what you could not check.

Budget: at most 12 web searches or page reads. You read and reason. You do not
train, benchmark or change the engine. If a measurement is needed, describe the
experiment that would make it.
