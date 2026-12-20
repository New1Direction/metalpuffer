# Head-to-head Breakout protocol

## Stage 1 · environment gate frozen before the first replay, 2026-12-20 UTC

The question is whether the current default-branch revisions can be compared
on PufferLib's CUDA Breakout. Test systems, never infer a causal hardware
effect. The historical study is a control for provenance only. No results
from it enter a fresh estimate. The built-in 37-feature task is excluded.

[Thresholds and dimensions](configs/parity.json) apply without adjustment to
both platforms. The independent reference is the actual upstream GPU source
through its reset and step kernels, compiled as C using the existing host
shim, host sinf/cosf and contraction enabled, zero-filled buffers and
default.ini then breakout.ini. The canonical host is this arm64 Mac.
No device trig substitution, forced action agreement between policies,
survivor filtering or trajectory re-seeding after divergence is permitted
for acceptance. Diagnostics may isolate a cause but cannot substitute for
a passing test. Use the same archived initial edge states and action tapes
on both devices. Each lane starts with upstream RNG index + 1. Generate
random, sticky and ball-tracking actions by parity_common.h on the CPU
reference, then replay those same decisions open loop. Keep free-running
and resynchronized totals separate. Require a second long-horizon run.
For edges use all six existing families plus equal-overlap simultaneous
brick contacts and maximum velocity. Run all 16 steps without correction.
Compare after reset and every decision, including after any divergence.

- Exact integers including tick, score, hits, lives, RNG, launches, brick
  words, rewards and terminal flags. Exact terminal game scores and elapsed
  frames as logged (a multiset per step for concurrent episode writers).
  Require identical discrete replay signatures across hosts for a joint pass.
- State maximum absolute error 2^-13 per component. This is two binary32
  spacings at the largest screen coordinate, far below a pixel. This is
  a *global* bound, including drift over complete trajectories. No NaN/Inf.
- All 118 observations checked at each step. Require the reference bf16
  exactly in the destination storage format. Binary16 can only round this
  range differently below its normal range, by at most 2^-25 (half a
  subnormal spacing). No tolerance for a changed bf16 bin at normal scale.
- Report maxima, means, absolute error sums, terminal drift, counts,
  coverage and first discrepancies. A failed component fails the gate.
  Preserve each failed attempt. A documented numerical implementation fix
  must repeat the whole battery before it can qualify. Never change physics,
  definitions, inputs or bounds to rescue an implementation.
- Eligibility is local first. A failing native build can be measured only
  as **non-equivalent**, in a separate descriptive series, never in a
  comparative ratio. A missing GPU does not invalidate a qualified
  single-system observation. Require *both* gates and the common evaluator
  for an official comparison. No fallback by option or manual override.

Training design and statistical decisions will be locked in a separate
commit before confirmation. No throughput or learning outcomes were
collected for this study before this gate was written.
