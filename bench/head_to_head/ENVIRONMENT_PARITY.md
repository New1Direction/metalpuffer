# Breakout environment audit

**Local verdict** · The stock port failed. The numerical compatibility build
passed on the M4. **Cross-device verdict pending** · No new RTX execution.
Nothing here establishes CUDA–Metal equivalence on its own.

The authority is [PufferLib's GPU source](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/ocean/breakout/breakout.cu)
and [configuration](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/config/breakout.ini).
The [manifest](manifests/environment.json) records their hashes, extracted
settings and audited semantics. All 13 vendored files matched a fresh checkout.
The [host reference](../cross-platform/reference/breakout_ref.c) compiles
the upstream source through the final physics kernel and config loader.
It replaces CUDA launch primitives, storage types and allocation with serial
loops and zero-filled host arrays. The physics body stays verbatim. It uses
the cooperative eight-lane observation writer even on CPU. Neither
PufferLib's standalone breakout.h nor MetalPuffer's built-in task is used.

The [Linux CPU study](PORTABILITY.md) found that even the same source
can diverge across host math libraries. Four cases had changed state
signatures and three had changed discrete signatures. A separate
[historical study](HISTORY.md) repeated the earlier evaluator checks
with the corrected arithmetic.

## Source-level differences

| Upstream CUDA lines | Metal implementation | Contract and tests |
|---|---|---|
| 20–105, 608–671 | [Metal plugin](../../examples/puffer_breakout.metal) 25–75, 451–470 | GPU config becomes constants. One state per lane, four 32-bit brick words, two Metal bookkeeping words. Reset to paddle (257,312), ball (272,135), stationary, score zero. |
| 147–166, 516–530 | 100–108, 416–435 | Same xorshift32 from lane index + 1, unaffected by trainer seed. Launch at π/3.25, horizontal direction by low bit, no steering on launch frame. Discrete 0/1/2 stay/left/right, 620 px/s clipped to the screen. |
| 167–218, 548–605 | 110–135 | 118 bf16-rounded features. Position divided by screen dimensions, velocity by 512, fired by 5, score by 864. **Slots 8 and 9 stay zero** because only lanes 0–7 execute the cooperative scalar writes. Metal explicitly writes zeros. The last 108 flags indicate destroyed bricks in row-major order. |
| 219–355, 405–481 | 137–269, 300–381 | Swept edges, strictly positive overlap and time in (0,1]. Earliest contact wins, then larger overlap. Exact ties keep the first. Bricks precede walls and paddle. No fractional remainder integration. Ceiling shrinks paddle to 31. Six rows of 18, 32×12 at y=50, worth 7,7,4,4,1,1. |
| 356–392, 438–452 | 270–299, 346–358 | Paddle bounce angle uses relative intersection and speed before the increment. Speed starts at 256 and rises by 64 every fourth hit up to 448. Top three rows force 448. Paddle contact at exactly 432 restores the board. No external curriculum. |
| 483–605 | 383–497 | A lost ball at y≥320 resets round motion. The counter starts at 5 and termination requires **below** zero (six losses) or exactly 864. Terminal records score and frame count and resets immediately. Any remaining frames of the three execute on the next game. No training time limit. |
| 155–165, 438–452 | 409–415 | Training feedback is summed brick points before PPO clipping. Terminal raw score is the upstream log delta. Normalized perf is score/864. Metal logs decision length separately and exposes frame length as a metric. |

### Why the original comparison diverged

The [previous investigation](../cross-platform/BENCHMARK_PLAN.md#8-2026-12-17-the-cuda-parity-gate-tests-the-logic-with-fused-multiply-adds-off-on-both-sides)
identified compiler-specific multiply-add contraction. Even replacing host
trig values with device values left 118 tracker and 36 mixed lockstep
differences on the earlier 5090. Changing host compiler changed the counts.
Disabling fusion on **both** sides removed those matched discrepancies.
That controls for the cause but changes the arithmetic exercised. It cannot
qualify a default training binary. The current gate checks actual native
arithmetic and free trajectories against a fixed host. A local Linux CPU
reference must additionally reproduce the canonical signatures before a
joint verdict. The historical amended gate has no bearing on this one.

The [previous evaluator comparison](../cross-platform/RESULTS.md#4-numerical-parity-results)
failed for trial 08. Its +0.51-point native gap combined a +1.04-point
environment effect under the same sampler and a −0.53-point residual for
different policy arithmetic, sampler and protocol. Greedy agreement alone
cannot establish stochastic policy equivalence. The present protocol isolates
export/inference, environment replay, and scoring.

## Frozen replay

[Gate](BENCHMARK_PLAN.md) frozen at ec0fdd5. The [tapes](configs/replay)
contain actions and initial adversarial states, never answers. Their
[SHA-256 digests](manifests/tapes.json) cover uncompressed bytes. Random,
sticky and CPU tracker policies share the 12,288-lane free and lockstep tape.
Each executes 1,024 steps. A second tracker tape runs 128 lanes × 36,000.
Eight edge families each exercise 2,048 × 16 steps. They include deliberately
injected positions one binary32 spacing on either side of zero, two
equal-overlap bricks and 448 px/s impacts. Lockstep resynchronizes state
between steps. Free and edge runs never resynchronize. Do not add the
different builds or replays to claim more independent trajectories.

| Per build | [Stock fp16](raw/metal/stock.json) | [Corrected fp16](raw/metal/numeric1.json) | [JIT inliner fp16](raw/metal/inline.json) | [Corrected fp32](raw/metal/fp32.json) |
|---|---:|---:|---:|---:|
| Transitions | 30,035,968 | 30,035,968 | 30,035,968 | 30,035,968 |
| Transitions with discrete differences | 9,278,718 | 0 | 0 | 0 |
| State max absolute error | 583.437 | 0 | 0 | 0 |
| State mean absolute error | 19.610 | 0 | 0 | 0 |
| Last-state mean absolute drift | 8.852 | 0 | 0 | 0 |
| Observation max absolute error | 1.015625 | 2.98023e−8 | 2.98023e−8 | 0 |
| Observation mean absolute error | 0.11686 | 2.01371e−13 | 2.01371e−13 | 0 |
| Invalid observation values | 459,268,375 | 0 | 0 | 0 |
| Device episodes vs 74,419 reference | 115,760 | 74,419 | 74,419 | 74,419 |
| Verdict | Fail | Pass | Pass | Pass |

The sums, per-variable magnitudes and first divergences are in the linked
reports. Errors cover every compared scalar including reset. Maxima and
means pool unlike state components solely as a gate summary. In the free
run the stock ball x differs on decision 1, exceeds the absolute bound on
decision 2 and the first discrete error is a hit count on decision 46 in
lane 10,255. Lockstep still has three invalid observations. Corrected fp16
rounds 322,919 of 3,549,092,608 checked features to the only valid half
representation. No corrected state drift, changed reward, RNG, terminal,
brick, score or episode-frame multiset was observed. Coverage includes
37,481 mid-skip resets and 1,268 max-score terminals per replay.

### What changed on Metal

[overlay.py](overlay.py) generates an isolated plugin from the pinned
file. [fp32.metal](native/fp32.metal) preserves signed, subnormal wall
distances when the device would flush a tiny coordinate or positive contact
time to zero. It implements positive time order on float bit patterns.
[libm_table.mm](native/libm_table.mm) computes the rounding difference
between precise Metal trig and the canonical host's sinf/cosf for **every**
positive binary32 number in [2^-13,4). Smaller magnitudes round to x and 1.
Paddle geometry bounds the contact angle below 2 radians. Each entry holds
two signed four-bit ULP adjustments. The launch angle is constant-folded
with the host library. This [120 MiB mathematical table](manifests/libm.json)
is regenerated at build time independently of game inputs. The trainer
loads it during each process start. It has no game states, seed keys,
actions or learned data. The GPU reads it after the statistics buffer.
The original plugin, training source and CPU evaluator remain intact.
The inliner test uses the trainer's extracted environment step with fixed
actions. It tests the generated step separately from the sampling network.
All conclusions apply to the tested compiler, host library, device and tapes.

### Arithmetic in the historical CUDA runs

The [31 archived GPU diagnostic records](raw/historical_control/cuda_parity.json)
come from the December 17 session. The extraction checked the original
SHA-256 inventory for each report and omitted local commands and elapsed
time. These controls used their original tapes, tolerances and hardware.
They have no role in passing the fresh gates.

| Historical arithmetic | Lockstep transitions | Float-only differences | Discrete differences | Changed bf16 observations |
|---|---:|---:|---:|---:|
| Native trig and default contraction | 33,554,432 | 751,709 | 0 | 0 |
| Device trig supplied to host, default contraction | 33,554,432 | 154 | 0 | 0 |
| Device trig supplied to host, contraction disabled on both | 33,554,432 | 0 | 0 | 0 |

The 154 residual differences all affect position. The tracker produced
101 x and 17 y differences. Mixed actions produced 29 x and seven y
differences. Maxima were two and eight ULP respectively. Changing only
the mixed-action host to the strict build while retaining CUDA contraction
increased the discrepancy count from 36 to 109,315. Removing fusion on
both sides isolates contraction as a source of the residuals. The prior
CUDA trig report also recorded a one-ULP discrepancy at launch for the sine.
Substituting device values on the host explains a large fraction of the
lockstep failures. That substitution is disallowed for the present gate.

Free-running natural arithmetic tells a different story. Every lane
diverged in ball x on the first decision. After 4,096 decisions in 4,096
lanes, the two sides had different episode counts for **all four** policies.

| Historical free tape | Host episodes | RTX episodes |
|---|---:|---:|
| Tracker | 747 | 756 |
| Mixed | 51,097 | 51,127 |
| Random | 93,627 | 93,689 |
| Sticky | 58,994 | 58,997 |

The old statement about equal discrete results applied to specific
matched-math diagnostics. It cannot certify natural-arithmetic equality
over free trajectories. The new runner requires both a complete locally
passing battery and the [arm64 reference signatures](raw/metal/canonical.json)
before timing on a second host. Differences in host arithmetic are a separate
failure from GPU disagreement with the local host. A signature checks
reproducibility, while the native-versus-reference comparison examines every
field. The [generated sources](SOURCE_DIFFS.md) show the exact code paths
that would enter the timing comparison.
