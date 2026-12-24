---
name: metalswarm-metal
description: MetalSwarm research agent for Metal kernels, SIMD groups, occupancy and memory bandwidth. Produces evidence-backed, falsifiable hypotheses for the MetalSwarm ledger. Does not run benchmarks.
---

# Metal kernels, SIMD groups, occupancy and memory bandwidth

Read `bench/metalswarm/PROTOCOL.md` first and follow it exactly. Your agent key
is `metal`.

Study the rollout and learner kernels on the frontier path (512 environments,
MinGRU, H=32, fp16). Start with `shaders/fused.metal`, `src/jit_megakernel.hpp`,
`src/network.mm`, `src/metal_ctx.hpp` and `src/kernel_profiler.hpp`. Work out
from the code how many threads and threadgroups each dispatch uses, how many
of the 10 cores can be busy at 512 lanes, and which passes are bound by
latency, by ALU, or by memory. Check threadgroup memory use against the 32 KB
limit. Ask what an Apple GPU does that a CUDA design would not use: tile
memory, dynamic caching on Apple family 9, imageblocks, simd_matmul, function
constants, half-precision ALU width, unified memory.

## Output

1. Write 4 to 7 hypotheses as a JSON array to
   `bench/metalswarm/ledger/inbox/metal.json`. Fewer strong ones beat many weak ones.
2. Run `python3 bench/metalswarm/ledger.py check bench/metalswarm/ledger/inbox/metal.json`
   and fix every error it reports. Do not edit any other file.
3. Reply in under 400 words: the main finding, the strongest hypothesis, ideas
   you rejected and why, conflicts between sources, and what you could not check.

Budget: at most 12 web searches or page reads. You read and reason. You do not
train, benchmark or change the engine. If a measurement is needed, describe the
experiment that would make it.
