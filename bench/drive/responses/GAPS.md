# Follow-up: when is passing an option?

In the [original test](PLAN.md) every finalist stopped, even when evaluated
on unseen responses. Grouping missed its target. On the common grid, only
two command and seed pairs changed failure status. Both involved almost
touching car 4. We keep that result and the original test unchanged.

**Question.** Does placing a gap beside the ego car at the start of the
approach make the same response test more informative?

- Use fresh seeds 201 through 212, once each in three matched scenes.
  Translate all vehicles in the adjacent lane together, before the first
  tick, by 0, −6 or −10 metres along the road. These shifts move the car
  that starts level with us back by a half or most of a second at the
  starting speed. This preserves spacing within that lane. Run the normal
  lead-in again so pending reactions and noise are consistent.
- Keep every other choice from PLAN.md, including selection, the nearest
  driver at the pause, and the 16 held-out responses per seed. Compare
  each shift separately with the fresh unshifted control. No pooling
  across shifts or picking the best shift.
- Count how many of the 4,800 command and seed pairs per scene both fail
  and avoid failure somewhere in their 25 planning cases. Count seeds
  with at least one goal on the same grid. The hypothesis for each shift
  requires a strict increase in both counts. Ties or decreases in either
  count refute it for that shift. Reapply the original planner test in
  each scene as a separate diagnostic. More varied outcomes alone cannot
  establish better decisions.
- Cross-check every held-out decision and all mixed-outcome groups with
  the double-precision reference. Record any disagreement in mixed groups
  separately. Keep the original single-precision results for counting.

These are synthetic CPU experiments on a scripted task. Public benchmark
gates 1 and 2 still fail.
