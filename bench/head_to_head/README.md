# Breakout on MetalPuffer and PufferLib

An audit of two reinforcement learning systems using the GPU Breakout from
PufferLib 5.0. All training starts from scratch. Eligibility depends on
trajectory replay, native policy validation and a common CPU evaluator.
The built-in MetalPuffer Breakout is excluded.

**This is a single-host result.** All 90 M4 confirmation policies scored
above 700 in their final evaluations. An authorized 5090 was unavailable,
and a failed M4 tuning trial independently blocks paired statistics for
this archive. No cross-system speedup or quality ranking is reported.

[Seven-page review PDF](output/pdf/breakout-m4.pdf) ·
**[Measured results](RESULTS.md)** · [Reproduction commands](REPRODUCE.md) ·
[Protocol](BENCHMARK_PLAN.md) · [Timing correction](AMENDMENTS.md) · [Test record](manifests/verification.json)

| Review question | Evidence |
|---|---|
| Which sources and devices? | [Pins and provider check](manifests/sources.json), [M4 build record](manifests/build_v2.json), [track definitions](TRACKS.md) |
| Are the games the same? | [Source differences and replay findings](ENVIRONMENT_PARITY.md), [generated diffs](SOURCE_DIFFS.md), [manifest](manifests/environment.json), [portable inputs](configs/replay/) |
| Do the host references agree? | [Linux CPU and build investigation](PORTABILITY.md), [offline controls](raw/host_tests/), [earlier evaluator checks](HISTORY.md) |
| Can others reproduce the result? | [Clean rebuild and repeated training](REPLICATION.md), [independent calculations](independent_check.py), [legacy GPU evaluator reconstruction](HISTORY.md#rebuilding-and-separating-the-earlier-gpu-evaluation) |
| How are weights scored? | [CPU evaluator](evaluate.py), [native inference validation](policy_trace.py), [second pass over archived policies](rescore.py) |
| How comparable is training? | [Matched update diagnostic](raw/metal/diagnostic/update.json), [workloads](configs/arms.json), [CUDA build generator](cuda_build.py) |
| Which runs count? | [Schedule rules](configs/protocol.json), [native selection](raw/metal/selection.json), [raw records](raw/metal/), [withdrawn attempt](raw/invalidated/v1/) |
| How do I inspect estimates? | [Per-run CSV](derived/runs.csv), [checkpoint CSV](derived/checkpoints.csv), [estimates and intervals](derived/summary.json), [vector figures](charts/) |

A measures a matched workload. B screens four native settings per system.
H repeats a fixed recipe at a shorter budget. C requires official same-M4
training support. A fresh result on a single system provides no cross-system
speedup or hardware attribution.

From the repository root, audit the committed study without starting a
trainer.

```sh
python3 bench/head_to_head/verify.py
```

The default check also verifies [SHA-256 for the entire study](manifests/study.sha256),
the published comparison table, historical rescoring and the separate CPU
portability controls. It accepts a faithfully recorded negative result.

Run fresh trials on an M4 with `bench/head_to_head/run_m4.sh` or on an
already available Linux RTX 5090 with `bench/head_to_head/run_5090.sh`.
Each uses a new folder, stops at a failed gate and keeps the evidence. The
scripts do not order hardware, open an account, post results or push code.

The [earlier cross-platform study](../cross-platform/RESULTS.md) and
[earlier two-layer M4 study](../looped_m4/README.md) are historical controls.
Their scores and clocks never enter a new estimate.
