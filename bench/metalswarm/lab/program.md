# Program

You are running the MetalSwarm laboratory on one of its target Macs: a base M4 Mac
mini, a base M4 MacBook Air or an M3 MacBook Air. `lab.py plan` says which. This
file is the human's half of the loop: what to aim at and in what order. It borrows its
shape from [autoresearch](https://github.com/karpathy/autoresearch): one locked
evaluator, one place to edit, and a loop that keeps or discards. It differs in
one way that matters. A better number is not kept until a second, separate
measurement agrees.

Read [RESEARCH_CONSTITUTION.md](RESEARCH_CONSTITUTION.md) first.

## Goals

They are goals, not promises. The archived figures come from a **base M4 Mac mini
with a fan**, measured outside this laboratory. Nothing has been measured on an
Air. On an M3 the distances below do not apply: take its own baseline first.

| Goal | Archived | Distance | Read this before trying |
|---|---|---|---|
| Breakout time to 700 under 0.500 s | 0.664 s median: 388 ms training, 280 ms scoring | 164 ms | The scorer's measured floor is 207 ms, so it can give up at most about 73 ms. Training must then lose about 91 ms. No loss of score is allowed, so the way there is bit-identical changes. The 12 open ones save about 115 ms if every one works at its middle estimate, and their savings overlap. Reaching 0.500 s needs new ideas |
| Over 20 M decisions/s sustained | 18.84 M at 2,048 environments, 7.9 M at the 512 the record recipe uses | 6% at the wide shape | Wide shapes learn less per decision. Throughput without a learning test does not count |
| 10,000 MiniGrid agents trained and checked in 60 s | 12.64 s for 2,048 on Empty 8x8, which scales to 61.7 s | 3% on that task | The other five tasks scale to 290 to 650 s. They need faster kernels, because fewer decisions per agent would have to show no loss of success at all. The trainer takes at most 16,384 agents per process |

Sources: [VERIFY_UNDER_100MS](../../VERIFY_UNDER_100MS.md),
[looped_m4](../../looped_m4/README.md),
[CAPACITY](../../learners/experiments/CAPACITY.md). The engine has changed since
those runs, so the first job on any target is a new baseline.

## First day on a target Mac

Plug in, turn off Low Power Mode, close everything, use a full clone, and stay
off the machine while it times.

1. `python3 -m unittest discover -s bench/metalswarm/lab/tests`. Then `lab.py
   bench`. The Metal programs have never run anywhere, so expect to fix something.
   A fix to a protected file needs the owner to run `lab.py lock`.
2. Commit. Then `lab.py campaign --hours 24`. It runs the A/A control first and
   stops if that fails. Order is by value per minute, so the cheap questions go
   first. The queue is budgeted at about six hours. Its last part is the
   Breakout campaign: the engine's new baseline, then the two bit-identical patches.
3. `lab.py verify`, then `lab.py report`. Commit the journal and store.

Interrupt whenever you like. The same command continues.

## The loop after that

1. `lab.py status` and `lab.py plan`. Read [NEGATIVE_RESULTS.md](NEGATIVE_RESULTS.md)
   before having ideas.
2. Pick agents with open questions that the new results touch. `lab.py think
   AGENT --usd 1` starts one, or `lab.py brief AGENT` prints its memory for a
   session you run yourself. At most three at once, and none while the machine is
   timing.
3. Register what survives. Explore first when you cannot say what number to expect.
4. Run a campaign. Verify. Report.
5. Turn each verdict into the next question, the refuted ones first: what was
   wrong with the mechanism?

## Where to look next

In order. Each builds on the one before.

1. **Hand-off costs** (`metal_dispatch`). They price persistent execution, indirect
   commands and event-driven scoring before anyone writes them.
2. **Register pressure and working sets** (`occupancy`, `gpu_memory`). They say which
   tensors are worth fusing.
3. **The matrix unit at small shapes** (`gemm-sme-outer`). If it wins, sweep shapes
   for the crossover and try the CPU gradient path.
4. **Overlap** (`concurrent`). Measure each unit alone, set equal durations, then
   register the claim that matters.
5. **Engine patches** from the inherited ideas in the agents' memories, ranked by
   MetalSwarm's ledger, those marked `exact` only. They keep every policy bit-identical,
   which is the one practical way to show that no score was lost. Check a kernel with
   `../emulate/emulate.py` and the code around it with `../emulate/startup.py` before
   either costs Mac time. They go through its campaign runner. The first two,
   `breakout-simd-local-groups` and `breakout-lazy-shader-startup`, are in the queue and
   apply on top of each other. Before merging one, also run `./metalpuffer --test-algo`.

## Questions only the owner can answer

- Does "verified" for 10,000 MiniGrid agents mean the trainer's own evaluation or a
  separate evaluator inside the 60 s? The first is what `minigrid-10k-larger-processes`
  times.
