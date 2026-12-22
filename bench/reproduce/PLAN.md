# Plan: rerun the README numbers on the release commit

Written and committed before any run. The rules are in
[BENCHMARK_RULES.md](../../BENCHMARK_RULES.md). Changes after the first run
go under Amendments and need fresh seeds.

## Breakout

**Question.** On seeds nobody has used, does the frozen `gpu-short` recipe
still train a PufferLib Breakout policy that averages at least 700 of 864
points, as quickly as the README says?

| Item | Choice |
|---|---|
| Game | PufferLib 5.0 Breakout at `64e4570`, through `examples/puffer_breakout.metal` |
| Recipe | `gpu-short` in [run_one.py](../learning/run_one.py), unchanged. It was tuned for Breakout |
| Target | Mean raw score of at least 700 over 1,024 games |
| Scorer | The separate CPU program in `bench/head_to_head`, one game per lane |
| Clocks | Launch to trainer exit, and launch to scored file. Compiling is outside both |
| Seeds | 280001 to 280030. Seed 280000 is the first launch after the build and is reported alone |
| Order | Seed order, one at a time, no retries |

**Reporting.** Show the median, the worst run and how many reached 700. A
crash, timeout or invalid run counts as a failure.

**Rule.** There is no opponent, so there is no winner. For each number the
README publishes the worse of the earlier study and this rerun: the slower
time, the lower score and the lower pass count.

**What would prove us wrong.** Fewer than 27 of 30 policies reach 700, or the
median time through scoring is one second or more. Either one removes the
Breakout headline until the cause is found.

## FourRooms with 2,048 independent policies

**Question.** Does one M4 train 2,048 separate FourRooms policies at about 32
million decisions per second, and do those policies win?

| Item | Choice |
|---|---|
| Game | MiniGrid-FourRooms-v0, rebuilt in Metal and [checked against Farama](../learners/ENVIRONMENTS.md) |
| What a policy sees | The whole board, a 5×5 patch around itself and the offset to the goal. This is easier than MiniGrid's usual 7×7 view, so scores cannot be compared with results that use it |
| Recipe | `fourrooms` in [confirm.json](../learners/configs/confirm.json), unchanged. It was tuned for FourRooms |
| Budget | 1,000,000 decisions and 16 environments per policy |
| Target | Mean win rate of at least 99% over 100 final games per policy |
| Clocks | Training time, and launch to exit including seven evaluations |
| Seeds | Ten launches. Launch `i` uses 30000001 + 2048 `i` and the 2,047 seeds after it, for `i` from 0 to 9 |
| Separate scorer | The policies from the last launch are saved and played again in a new process. Every game is then replayed in the official Farama MiniGrid |

**Reporting.** Show the median and worst launch, the mean win rate, the lowest
policy and how many of the 20,480 policies won at least 95% of their games.

**Rule.** Publish the worse of the earlier three-run median and this one.

**What would prove us wrong.** A mean win rate below 99% in any launch, a
median rate below 28 million decisions per second, or any game whose result
differs in Farama. Any of these removes FourRooms from the README.

## Machine

One Mac mini with a base M4, 10 GPU cores and 16 GB. AC power, no other
benchmark or build running. Swap, memory pressure, power source and thermal
warnings are recorded before and after each block. If another heavy job starts
during a block, the block is kept and marked as disturbed, and the next unused
seeds are run.

## Amendments

**1. December 22, 2026, before the first run.** An independent review of the plan
and the evidence found these problems. No launch in this plan had started.

- **Earlier results.** "The earlier study" left out later runs of the same Breakout
  recipe. The comparison now uses every recorded seed that wasn't used for tuning:
  223 seeds, of which 219 reached 700. The lowest averaged 622. They are in
  `heldout.csv` and `first_launch/observations.csv` in `bench/learning`, and in
  `launches.csv` and `pairs.csv` in `bench/verification/evidence`. The README
  gives the total over all of these and this rerun.
- **What FourRooms policies see.** The table above is wrong to say "the whole
  board". They get a 5×5 patch around themselves, their own position and the
  direction and distance to the goal.
- **Pass mark.** The command uses the same mark as the plan: at least 9 in 10
  Breakout policies must reach 700. The first launch must also finish, and the
  original scorer must confirm the games it checks. 700 is our own target.
- **Untrained score.** Each FourRooms launch also scores its 2,048 policies before
  training.
- **Disturbed blocks.** A block is disturbed if the CPU was less than 90% idle in
  the reading before or after it. That is decided from those two readings alone. A
  disturbed block's times are reported here but not in the README, and the block
  is run again on the next unused seeds. Its scores always count.
- **Which numbers are published.** For each time, the README gives the worst of the
  earlier timing study and every block that wasn't disturbed.
- **The Farama replay** covers the 2,048 policies of the last launch, not all
  20,480.
