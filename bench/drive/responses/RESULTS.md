# Which driving decisions depend on another car?

**Start with the 6 m shift.** In that layout, changing one adjacent driver's
preferences switched the outcome between failure and nonfailure for 1,056 of
4,800 command and seed pairs. The matched unshifted layout had zero switches.
That makes the shifted scene a useful place to test a policy that decides
when to pass. The experiment did not establish that grouped planning is better.

## Reproduce and inspect

From the project root, with C11, C++17, Bash and Python 3 installed, run

```sh
bash bench/drive/responses/run.sh
```

Open `runs/drive/responses/traffic.html` in a browser. The four CSV files
in that folder contain the individual rollouts. Logs give the selected IDs.
In **6 m back**, pick seed **202**. The dense search chose #2599, reaching
the goal 13 times and crashing 3 times. The grouped search chose #5750
and stopped in all 16 cases. Select **Sparse #594** to inspect another
passing attempt on the common grid. The command map shows the planning
cases. The table below the response grid shows the separate evaluation.

## What was tested

The [original plan](PLAN.md) held the paused world fixed and varied the
preferred speed and following time of the closest driver in the next lane.
The [follow-up](GAPS.md) moved traffic in that lane back together before
the approach. All three follow-up layouts used the same fresh seeds.

Dense evaluated 10,000 commands against unchanged traffic. Grouped evaluated
400 commands against 25 responses each. Sparse reused the corresponding
400 nominal rows from Dense. The search ranks failures first, then summed
score, then command ID. Each method selected one command per seed, tested
against 16 unseen responses for that seed. These 192 cases per method and
layout share just 12 starting scenes. They are correlated stress cases.

Each cell gives **crashes / goals / stops**. There were no road departures
in evaluation. Remaining cases were moving when the three seconds ran out.
A stop means a live car below 0.05 m/s at the end. A goal is passing the
parked car and reaching the simulator's goal line.

| Traffic layout | Dense | Sparse | Grouped | Mixed outcomes on the common grid | Seeds with any goal on that grid |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0 / 0 / 192 | 0 / 0 / 192 | 0 / 0 / 192 | 2 / 4,800 | 0 / 12 |
| Fresh control | 0 / 0 / 192 | 0 / 0 / 192 | 0 / 0 / 192 | 0 / 4,800 | 0 / 12 |
| 6 m back | 10 / 166 / 16 | 11 / 165 / 16 | 0 / 112 / 80 | 1,056 / 4,800 | 12 / 12 |
| 10 m back | 0 / 152 / 0 | 0 / 152 / 0 | 0 / 180 / 0 | 136 / 4,800 | 12 / 12 |

Both shifts increased the number of mixed outcomes and the number of
seeds where passing was possible, meeting the follow-up criterion.
**No layout met the original target** of fewer failures than Dense while
maintaining or increasing goals. At 6 m, all avoided crashes came from
seeds 202, 206, 208 and 211, where Grouped stopped for every response.
At 10 m, the extra goals came from seeds 207 and 209 alone.

## What to try in MetalPuffer

The [survey's scenario-based planning entry](https://github.com/Qixiang-Zhang/Awesome-DMDD-DP4AD/blob/b5259a36675d339c835da0cec91786789719be0c/README.md#L193)
and [AI4Driving's controlled scenario exercise](https://github.com/Qixiang-Zhang/AI4Driving/blob/69a083764f1b096f6538cdb950fd458ff9e70261/001.md#L27-L35)
fit Drive's existing split between a command and a scenario. The GPU
[branching layer](https://github.com/New1Direction/metalpuffer/blob/8fc27ecdd2a44918245412e35cbaa39dcbace961/shaders/futures.h#L44-L84)
already groups them. The [2D Drive simulator](https://github.com/New1Direction/metalpuffer/blob/8fc27ecdd2a44918245412e35cbaa39dcbace961/examples/gpu_drive.metal#L23-L42)
currently ignores the scenario index.

For a learned version, try one policy call at the pause to propose commands
alongside braking, coasting and steering baselines. Keep the scripted
continuation and the same physics checks. This adapts the idea of
[policy proposals and rule-based scoring](https://github.com/Qixiang-Zhang/Awesome-DMDD-DP4AD/blob/b5259a36675d339c835da0cec91786789719be0c/README.md#L428).
It avoids needing a neural inference pass at every simulated tick. Compare
with the 400-command grid on new starting scenes at the same rollout budget.
Track stops and goals alongside crashes. If the controller changes, also
measure braking transitions and jerk as suggested by
[AI4Driving's controller comparison](https://github.com/Qixiang-Zhang/AI4Driving/blob/69a083764f1b096f6538cdb950fd458ff9e70261/003.md#L71-L85).

## Scope and checks

This is a local CPU study using the Drive transition code from MetalPuffer
`8fc27ec` on Linux x86-64 with GCC 14.2. The four CSV files matched byte
for byte on a repeat. The double-precision C reference agreed on the event,
hit ID and tick count for every held-out case and every branch of every
mixed group, within 1 mm for clearance and 1 cm for final longitudinal
position. Both implementations share the driver and traffic assumptions.
The Python report recomputes all winner IDs from the raw planning rows.

The task is synthetic and the driver scripted, so public benchmark gates
1 and 2 fail. Nothing was trained. No Metal GPU run, timing comparison,
traffic probability estimate or real-world safety claim follows from this.
