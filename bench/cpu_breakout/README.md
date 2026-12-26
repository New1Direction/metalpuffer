# CPU-only Breakout trainer

This trains a policy for PufferLib 5.0's Breakout on the CPU alone, then scores it
over 1,024 games. In a [100-pair test](../breakout_final/README.md) on a base M4
it took a median of 282 ms from launch to scored policy. Read that page for the
limits of the result.

```bash
make reproduce-cpu
```

This builds the trainer and the scorer, trains one policy to get the slower first
launch out of the way, then trains and scores 30 more. It needs an Apple silicon
Mac with the Xcode Command Line Tools. It has only been timed on a base M4. The
[plan](PLAN.md) lists the seeds and the machine conditions. A previous run
used those seeds on another revision and missed the restart and swap
requirements. The [integration check](../reproduce/INTEGRATION.md) uses
separate seeds and makes no timing claim.

To train a single policy, build once and pick a seed:

```bash
bash bench/cpu_breakout/build.sh
python3 bench/cpu_breakout/run_one.py 7 bench/cpu_breakout/runs/seed-7
```

## How it works

- **One recipe.** The settings were tuned for this game. The trainer refuses to
  start with any others.
- **Eight inputs.** The policy reads the position of the paddle and the ball, the
  ball's speed, the balls used and the score. It ignores the other 110
  observations, which include every brick.
- **Nine processes.** PufferLib's game keeps its state in global variables, so each
  process plays its own games. They share memory and learn together. A seed gives
  the same network with any number of processes.
- **The same game twice.** Training and scoring link the same compiled copy of
  PufferLib's C code.
- **A faster scorer.** `scorer/` plays the same games as the original scorer in less
  time, because it skips the weights that are zero.

## Check it

| Command | What it checks |
|---|---|
| `make -C bench/cpu_breakout/trainer OUT=$PWD/bench/cpu_breakout/build check` | Gradients, the optimizer, sampling, saved files and refused settings |
| `cd bench/cpu_breakout && python3 -m unittest` | The launcher |
| `bench/cpu_breakout/build/scorer/check mpw:$PWD/bench/cpu_breakout/runs/seed-7/net.mpw 7000007 10 >/dev/null` | Every decision of the policy from seed 7 against the original network code. It fails if one differs |

Run `build.sh` before the first check. The published trainer also checks the
entire input repetition count before accepting a recipe. The test driver uses
a temporary directory so it leaves existing runs alone.
