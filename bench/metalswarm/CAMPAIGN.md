# MetalSwarm

MetalSwarm searches for faster ways to train Breakout to a verified score of
700 on a base Apple M4. Six research agents propose hypotheses with checked
evidence. A ledger ranks them. A campaign runner tests them on your Mac, one
launch at a time, and rejects anything slower, worse at the game, or unproven.

**Nothing here has been measured on a MacBook Air yet.** The system was built
in a Linux container with no Apple GPU. The campaign runner has been tested
against a fake machine, and its launch and scoring path was run on Linux with a
stand-in trainer. Its first real run will be yours. Results so far come from
the [learning twin](#the-learning-twin), which counts decisions and says
nothing about milliseconds. The built page is [dashboard.html](dashboard.html).

This campaign tests Breakout time-to-700. The [laboratory](lab/README.md) built on
top of it tests any hardware claim, keeps a permanent record and can run this
campaign as one of its experiments.

## Run the campaign

You need an M4 Mac, the Xcode command line tools and Python 3.10 or later. Plug
in the charger, turn off Low Power Mode, close the browser, and leave the Mac
on a hard surface. The runner keeps it awake and stops when less than 5 GB of
disk is free. Use a full clone, because the parity gate compares against an
old commit.

```bash
git clone -b claude/metalswarm-lab https://github.com/New1Direction/metalpuffer.git
```

```bash
cd metalpuffer
```

Check the machine without starting anything:

```bash
python3 bench/metalswarm/campaign.py preflight
```

Run for at most 24 hours. It ends earlier when it runs out of experiments:

```bash
python3 bench/metalswarm/campaign.py start bench/metalswarm/runs/air-1
```

A new campaign starts after the highest seed any earlier one in this checkout used.
After Ctrl-C, a crash or a reboot, continue. At most one pair of launches is
lost:

```bash
python3 bench/metalswarm/campaign.py resume bench/metalswarm/runs/air-1
```

To measure this Mac's baseline and test nothing, add `--baseline-only` to `start`.

Watch it on a live page on localhost. An open browser uses the GPU, so glance at
it and close it. The runner waits while other programs are busy:

```bash
python3 bench/metalswarm/dashboard.py serve --campaign bench/metalswarm/runs/air-1
```

Before using a result, rehash the raw files and recompute every verdict:

```bash
python3 bench/metalswarm/campaign.py verify bench/metalswarm/runs/air-1
```

## What a campaign does

1. **Freezes a plan**: commit, thresholds, seeds, experiment order, and hashes
   of the environment, evaluator, clock, patches and its own code.
2. **Measures the baseline.** The unchanged engine must pass its own gradient,
   environment and parity tests. Then two independent builds of the same source
   run against each other. If they appear to differ, the campaign stops,
   because no comparison on that machine can be trusted. Cold launches and a
   ten-minute sustained run follow, with GPU busy time and thermal pressure.
3. **Tests one hypothesis at a time**, in ledger order. A patch is built in its
   own git worktree. Control and candidate alternate in random order on the same
   fresh seed. [PROTOCOL.md](PROTOCOL.md#acceptance) lists what rejects one.
4. **Records everything** in `events.jsonl`, where each line carries the hash
   of the line before it, beside the raw files of every launch, including the
   failed ones.

Only one launch runs at a time. The runner waits for other GPU users to go
quiet, rests under thermal or memory pressure, and rests when the control
drifts 5% slower than baseline.

**No loss of score is accepted**, by the owner's decision. A change passes only if
its policies are bit-identical or its score is shown to be at least as good. One
that learns equally well by another path will almost always fail, because seeds
differ far too much to prove equality. [Why](PROTOCOL.md#acceptance).

## The learning twin

`twin/` is a C++ copy of the trainer's math: the same initialization, network,
losses, clipping, Muon and AdamW steps and permutations, playing PufferLib's
reference physics. It runs anywhere, so a claim about learning can be tested
before it costs Mac time. It uses 32-bit floats and its own action draws, so
compare distributions, never single seeds. It cannot measure time.

```bash
bash bench/metalswarm/twin/build.sh
```

```bash
bench/metalswarm/build/twin check
```

```bash
python3 bench/metalswarm/twin/cohort.py table bench/metalswarm/twin/specs/confirm.json
```

`check` compares gradients with finite differences and 1.5 million environment
transitions with the reference. The twin's scorer gave the same score and
length as the repository's evaluator in 384 of 384 games.

### What the twin found

**It reproduces the M4.** On the 24 seeds of the archived gain study, its mean
is within 20 points of the M4 mean for all five settings, from 838.6 against
847.5 for the good one to 168.4 against 164.2 for the broken one. The unchanged
recipe averages 853.6 over 48 seeds and 842.4 over 120 others, against 853.4 for
the 30 published M4 runs. It misses 700 on 3 of those 168 seeds (1.8%), against
4 of 247 (1.6%) on the M4.

**Most shortcuts lose score.** 48 paired seeds each, against the 172-rollout
recipe:

| Change | Decisions | Mean change [95% interval] | Below 700 | Below 800 |
|---|---:|---:|---:|---:|
| Unchanged recipe | 2.82M | | 1 | 1 |
| Stop at 156, schedule still 172 | 2.56M | -2.3 [-5.2, -0.4] | 1 | 2 |
| Bootstrap the value after the last step | 2.82M | -2.7 [-14.5, +10.1] | 0 | 3 |
| Stop at 142, schedule still 172 | 2.33M | -7.8 [-13.8, -2.8] | 1 | 5 |
| Same, averaging the last 16 rollouts of weights | 2.33M | -11.5 [-19.8, -4.6] | 1 | 6 |
| 640 environments, 150 rollouts | 3.07M | -11.2 [-26.1, +3.4] | 2 | 7 |
| Two larger updates per rollout, 1.41 times the rate | 2.82M | -29.9 [-48.8, -12.9] | 2 | 9 |
| 140-rollout schedule | 2.29M | -32.5 [-54.3, -14.2] | 3 | 10 |
| 1,024 environments, 16-step horizon | 2.82M | -66.4 [-113.1, -31.1] | 9 | 12 |

[The spec](twin/specs/screen.json) lists all twelve arms. The 140-rollout
schedule was the ledger's first choice before this. It is now near the bottom.

**One survives, at a small cost.** On 120 fresh seeds, stopping at 156 lost 3.3
points (interval 0.9 to 5.7), with 2 seeds below 700 in both arms and 17 against
14 below 800. That passes the rule fixed before the run, just: the limit was 3
more seeds below 800. It would save about 33 ms by the ledger's arithmetic.
Stopping at 152 lost 6.9 points and at 148 lost 8.8, so the edge is close.

The owner has since ruled out any loss of score, so it will not be tested.

## Checking an engine change without a Mac

There are two tools, one for kernels and one for the C++ around them.

`emulate/` compiles the rollout kernel that the engine generates as C++ and plays
Breakout with it: every GPU thread is a fiber, with real barriers, in random order.
It compares every buffer of two versions byte by byte.

```bash
python3 bench/metalswarm/emulate/emulate.py PATCHED_CHECKOUT
```

`patches/simd-local-rollout-groups.patch` agreed with the unpatched kernel over
687,360 decisions. Bugs planted in the kernel, down to one changed rounding, were
all found. The emulator cannot measure time, and it cannot show how Apple's compiler
rounds. The campaign checks the second on the Mac: one different weight hash in any
pair rejects the patch.

`emulate/startup.py` runs the engine's own `main` and trainer on a stand-in for
Metal that executes nothing and writes everything down. It compares what two
versions send to the GPU, in order: libraries with their options, pipelines,
buffers, arguments, dispatches, and the data the CPU wrote.

```bash
python3 bench/metalswarm/emulate/startup.py CHECKOUT PATCHED_CHECKOUT
```

`patches/lazy-pruned-shader-startup.patch` sends the same work in 13 configurations,
from the published recipe to self-play and TD3, with 19 pipelines made instead of 190.
Eight mistakes planted in it were all found. This tool needs an Objective-C runtime
with ARC. Name its build folder in `LIBOBJC2`:

```bash
git clone --depth 1 --recurse-submodules https://github.com/gnustep/libobjc2 && cmake -S libobjc2 -B libobjc2/build -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DTESTS=OFF -DOLDABI_COMPAT=OFF -DEMBEDDED_BLOCKS_RUNTIME=ON && make -C libobjc2/build
```

## Ledger

`ledger.py rank --md` prints all 36 hypotheses, ranked by confidence times
estimated saving, per minute of M4 time. `ledger.py merge` refuses a hypothesis
whose quote is not in the file it cites. It cannot check quotes from web pages.
The estimates belong to the agents. What was learned later is in
`ledger/rulings.json`.

The best remaining opportunities, before any Mac measurement:

| # | Hypothesis | Estimated saving, ms | Confidence | Can launch now |
|---:|---|---:|---:|---|
| 1 | `mingru-cpu-share-in-short-recipe`: Turning the adaptive CPU+SME2 gradient share back on in the 172-rollout recipe cuts trainer time by about 36 ms without lowering scores | 15 to 43 | 0.60 | not worth it: it changes policies, so it must prove a score at least as good |
| 2 | `cut-dead-cosine-tail`: Stopping gpu-short at rollout 156 while the cosine still ends at 172 leaves the paired score unchanged and saves about 33 ms | 20 to 45 | 0.60 | ruled out: it loses score |
| 3 | `muon-threadgroup-latency`: The Muon step costs about 65 us per update regardless of batch, and at least a third of that is barriers and idle ALUs rather than Newton-Schulz arithmetic | 4 to 28 | 0.42 | needs a patch |
| 4 | `simd-local-rollout-groups`: Running the megakernel as 64 one-SIMD-group threadgroups of 8 environments, instead of 8 groups of 64, cuts rollout GPU time by at least 20 percent at 512 environments | 0 to 50 | 0.33 | yes, [patch](patches/simd-local-rollout-groups.patch) |
| 5 | `deterministic-fixed-cpu-share`: A fixed CPU share on one CPU thread keeps weights bit-reproducible and still saves about 20 ms of training | 0 to 35 | 0.35 | not worth it, for the same reason |
| 6 | `incremental-brick-encoder`: Carrying the brick part of the encoder output in registers and updating it only when a brick changes cuts rollout GPU time by at least 15 percent | 0 to 35 | 0.28 | needs a patch |
| 7 | `open-flight-step-powered-retest`: The rejected collision-free flight step saves at least 8 ms of scoring when it is measured on fixed exports with enough pairs | 0 to 20 | 0.45 | needs a patch |
| 8 | `lazy-pruned-shader-startup`: Compiling only the shader libraries and pipelines the run uses, with the remaining libraries built in parallel, removes at least 3 ms from the median warm launch-to-exit time without changing one byte of net.mpw | 3 to 11 | 0.50 | yes, [patch](patches/lazy-pruned-shader-startup.patch) |
| 9 | `rollout-stage-observation-once`: Staging all 120 observation columns in one pass instead of four chunks cuts the 512-environment rollout by at least 10% with identical bits | 3 to 33 | 0.40 | needs a patch |
| 10 | `rollout-simdgroup-local-horizon`: Replacing all 13 threadgroup barriers per decision step with SIMD-group-local work shortens the 512-environment rollout by at least 15% with identical bits | 3 to 34 | 0.35 | needs a patch |
| 11 | `scorer-worker-thread-qos`: Running each scorer worker on a new pthread created with user-initiated QoS recovers about 10 ms of time the workers spend off the CPU | 0 to 25 | 0.30 | needs a patch |
| 12 | `fixed-budget-140-rollouts`: A 140-rollout cosine reaches the same 1,024-game score as the 172-rollout recipe | 33 to 107 | 0.05 | yes |
| 13 | `two-updates-higher-muon-rate`: Two 8,192-sample updates per rollout with a larger Muon rate learn as well as four 4,096-sample updates | 0 to 77 | 0.05 | yes |

Rows 4, 9 and 10 change the same rollout kernel, so their savings overlap. So do
1 and 5. `ledger/rulings.json` lists what was ruled out, including two ideas
that need the owner's decision because they touch the scoring or its clock.

## What came from DemoLab

The evidence rules are adapted from the `deep-research` and `research-visuals`
skills in [google-gemini/demolab](https://github.com/google-gemini/demolab)
(Apache-2.0). No code or text was copied.

| DemoLab idea | Here |
|---|---|
| Parallel agents with separate angles and a search budget | Six agents, at most three at a time, 12 searches each |
| Exact quotes from primary sources for key numbers | Every repository quote is checked by a program |
| Partial findings and gaps instead of looping | Agents report gaps, and conflicts are kept, as in [FIELD.md](FIELD.md) |
| A fresh verifier for important claims | The original evaluator audits every confirmed candidate |
| Exact charts in standalone SVG, tables as text | The dashboard, drawn only from raw files |
| Cut every mark that does no work | One accent color and direct labels |
| Image generation for illustrations | Left out |

## Limits

- The Mac paths have never run on a Mac. Expect to fix something on the first
  try. No patch has been compiled by Apple's compiler. For `lr-total-steps`, the
  flag parser and schedule were compiled and tested alone. For
  `simd-local-rollout-groups`, the kernel ran in the emulator and the C++ was
  type-checked against stand-ins for Apple's headers. For
  `lazy-pruned-shader-startup`, the patched trainer ran on a stand-in for Metal.
- The campaign's gates run `--test-grad` and `--test-env`, not `--test-algo`, which
  holds most tests of other recipes. Run it before merging a patch.
- Seven of the 36 hypotheses can be launched today. Five of them change the policies,
  so the no-loss rule will almost always reject them. Others need an engine
  patch first, and the dashboard says so.
- The published runner checks 16,384 decisions per rollout, so shapes such as
  640 environments cannot be timed without changing it.
- Each sustained run is a single run and decides nothing.

## Tests

```bash
python3 -m unittest discover -s bench/metalswarm/tests
```
