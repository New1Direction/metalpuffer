# Fixed worker assignment diagnostic

All twelve repeated pairs with CPU sharing disabled had byte-identical
rollout 7 and rollout 16 exports. Neither adaptive nor fixed 25% CPU
sharing reproduced a single pair. The reported fixed shares were 0.250
for both lagged and synchronous work in all 24 relevant launches.
[These initial comparisons](../raw/repeatability/) predate this follow-up.

In [CpuMinGru::Impl::work](../../../src/cpu_mingru.mm#L1277) the next
available worker takes a chunk from an atomic counter. Each worker sums
gradients in its own workspace. The caller sums these partials in worker
order, so assignment changes floating-point grouping. Fixing the total
CPU fraction leaves this mechanism in place.

Compare the exact same 72-job schedule from [the preceding
specification](REPEATABILITY.md) to a separately linked diagnostic
executable. Replace only chunk assignment with cyclic assignment.
Worker i handles chunks i, i + N, i + 2N, etc. N is the number of
workers including the calling thread. Preserve the number of workers,
chunk size, per-chunk code, order of final summation and all training
inputs. Keep all three CPU fractions. Check both export points, count
value differences and compare disabled-share exports with the first
diagnostic as a negative control. Retain all failures. No new seed or
performance claim. This is an explanation of repeatability in these
runs, with no changes to any performance executable or result.
