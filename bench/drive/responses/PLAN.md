# Does the driver beside us change the decision?

Can Drive reduce crashes and road departures on unseen traffic responses by
spending the same branch count on fewer commands and more responses per command?

This is an exploratory CPU experiment against MetalPuffer `8fc27ec`. It fails
public benchmark gates 1 and 2 because the task is internal and the driver is
scripted. No timings, trained policy or road safety claims.

## Fixed protocol

- Use all 12 seeds from 101 to 112 inclusive, once each. Coast for 40 ticks in
  `stopped-lead-traffic`, hold each command for 4 ticks, then use the scripted
  driver to the first event or tick 60. Keep every seed, including ties.
- In each copy of the paused world change only the preferred speed and time
  headway of the closest vehicle in the other lane (break distance ties by
  lower vehicle ID). Never change current speed, position, queued decisions
  or noise. These are synthetic stress cases with equal weights.
- Cross headways of 0.4, 0.7, 1.0, 1.3, 1.6 seconds with preferred speed
  offsets of -4, -2, 0, +2, +4 m/s. Put the unchanged case first. Reserve
  the 16 combinations of the adjacent midpoints for evaluation only.
- **Dense** uses the standard 10,000 commands with unchanged traffic.
  **Grouped** uses 400 commands times 25 responses. **Sparse** uses the
  same 400 commands with unchanged traffic to isolate the grouping effect.
  Sample 20 indices per axis over the full lattice, including both endpoints,
  coast and straight. Rank by fewest failures, highest summed Drive score,
  then lowest original command ID.
- For each of the three selected commands replay the same 16 held-out cases.
  Primary target for grouped is strictly fewer total failures (crash or
  off-road) than dense across all 192 cases, with at least as many goals.
  A tie in failures, extra failures or fewer goals refutes the proposed
  benefit here. Equal branch counts need not mean equal execution time.
  Also report progress, stops (live below 0.05 m/s), minimum clearance
  and how often a nominal nonfailure fails under any planning variant.
  Report these diagnostics separately, without changing the winner rule.

## Motivation

[AI4Driving 001](https://github.com/Qixiang-Zhang/AI4Driving/blob/main/001.md#L27-L35)
suggests holding the scene fixed and varying when another driver yields.
Drive has no intersections. We vary one nearby driver's following behavior
instead. The [DMDD survey's highway planning entry](https://github.com/Qixiang-Zhang/Awesome-DMDD-DP4AD/blob/main/README.md#L193)
motivates comparing actions across responses. Neither source supplies this
test or these parameter ranges.
