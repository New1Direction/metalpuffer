# 10,000 independent policies in one process

This records an earlier build. The official run was done once, on 25 December 2026, from commit `1d7d265`. It passed. The
question, seeds and rules below were committed before it and have not changed.

## Result

| | Launch 1 | Launch 2 | Launch 3 |
|---|---:|---:|---:|
| Policies trained at the same time | 10,000 | 10,000 | 10,000 |
| Won at least 95 of 100 final games | 9,995 | 9,997 | 9,995 |
| Reached the published gate of 60 | 10,000 | 10,000 | 10,000 |
| Lowest policy, games won | 92 | 69 | 92 |
| Games won by all policies | 99.93% | 99.93% | 99.94% |
| The same games before training | 3.27% | 3.33% | 3.25% |
| Peak memory of the process | 5.06 GB | 5.06 GB | 5.06 GB |
| Peak Metal memory | 5.01 GB | 5.01 GB | 5.01 GB |
| Memory pressure, worst | normal | normal | normal |
| Swap growth | none | none | none |

- Every launch had 10,000 different weights and optimizer states, and 160,000 different level streams.
- **The official Farama MiniGrid confirmed all 10,000 policies of launch 3** over 1,000,000 games and 20,264,119
  decisions. For launches 1 and 2 the trainer's own evaluator is the only scorer.
- **The 60-second target was missed by a wide margin.** Each launch took a little over five minutes. The Mac was 87.9%
  idle after launch 3, under the 90% this page asks for, so these times are not published as a result.

Raw data: [one row per policy](experiments/ten-thousand/policies.csv.gz), [summary and machine
record](experiments/ten-thousand/result.json).

## The question

Can one base M4 with 16 GB train 10,000 separate MiniGrid FourRooms policies at
the same time, and does each of them learn?

## Run it

Install the official Farama MiniGrid once by following
[ENVIRONMENTS.md](ENVIRONMENTS.md). Then, from the repository root:

```sh
make reproduce-10k PYTHON=/path/to/venv/bin/python
```

Allow at least 20 GB of free disk space for the full run. `PYTHONPATH` must point at the Farama checkout. The command builds the trainer,
trains three launches one after another, checks them and writes one row per policy
to `bench/learners/runs/`. Expect about 30 minutes. It stops before training if
Farama is missing.

| Setting | Value |
|---|---|
| Game | MiniGrid-FourRooms-v0, rebuilt in Metal and [checked against Farama](ENVIRONMENTS.md) |
| Policies | 10,000 per launch, all trained at once in one process |
| Recipe | `fourrooms` in [confirm.json](configs/confirm.json), unchanged. It was tuned for this game |
| Budget | 1,000,000 decisions and 16 games at a time per policy, 10 billion decisions per launch |
| Final score | 100 new games per policy |
| Launches | 3, each with new seeds |
| Seeds | 3,300,000,001 to 3,300,030,000. Launch `i` starts at 3,300,000,001 + 10,000 × (`i` − 1) |
| Clock | Process launch to the last evaluation reported. It includes startup, compiling, training and all seven evaluations. It leaves out building, scoring the untrained policies, saving weights and the Farama replay |

**The seeds are new.** `python3 bench/learners/fresh_seeds.py 3300000001 30000`
read the 10,618 different files at the tip of all 106 local branches and tags, 7.0
GB with the records unpacked. No number in any of them falls inside the block. The
same check on a used block, 7,140,001 onwards, found 6,325 mentions. Work on this
page used seeds from 52,000,001 to 55,310,000 and the published capacity seeds.

## What the words mean

**Independently trained.** Each policy has its own weights, optimizer state, 16
games, random numbers and score. Nothing passes between policies. They do share one
recipe, one process and the same GPU commands. The trainer promises that a policy
with a given seed and recipe ends with the same bytes whether it trains alone or
beside thousands of others, on the same build and Mac.

**Verified.** Three things hold for the policy:

1. It finished all 1,000,000 decisions without a numerical or game error.
2. Its weights, optimizer state and random streams belong to no other policy.
3. A new process loads its saved weights and plays its 100 final games again.
   The official Farama MiniGrid replays every action and agrees on each step,
   reward and ending, and the games match those scored in training.

Farama replays all 10,000 policies of the last launch. For the first two launches
the trainer's own evaluator is the only scorer. An archived check of one million
FourRooms decisions and 10,481 resets took 47 seconds in one process. One million
games of about 20 decisions each should therefore take 5 to 10 minutes on eight
processes. That is an estimate. Farama was not installed when this page was written.

## The rule

Report how many of the 10,000 policies in each launch win at least 95 of their 100
final games. Beside it, report how many reach the published gate of 60, the lowest
policy, the mean win rate and the same scores before training.

The claim holds only if all of these are true:

- every launch finishes with 10,000 separate results and no faults
- in every launch at least 9,900 policies win 95 or more games
- Farama confirms all 10,000 policies of the last launch
- the process stays under 8 GB and swap grows by less than 500 MB

We do not expect all 10,000 to pass. In the [published runs](experiments/CAPACITY.md)
6,141 of 6,144 FourRooms policies won at least 95 games, which suggests about 9,995.

**What would prove us wrong.** Any of the lines above failing, two learners sharing
any state, or a policy whose result depends on how many others trained with it.

**Failures count.** A policy that misses 95 stays in the 10,000. So does one whose
games Farama does not confirm. A launch that crashes, runs out of memory or is
stopped by the memory limits is reported as failed and is never replaced. A new
attempt needs new seeds and both are reported.

Time never decides the verdict. The script marks a launch as disturbed if the Mac is
less than 90% idle just before or after it. Do not publish times from such a launch.

## Why FourRooms

| Task | Random moves win | Untrained policies win | Published policies win |
|---|---:|---:|---:|
| Empty 8 | 20.5% | 20.5% | 100.00% |
| DoorKey | 2.5% | 75.0% | 99.97% |
| **FourRooms** | **3.4%** | **3.4%** | **99.94%** |
| KeyCorridor | 0.3% | 16.6% | 99.94% |
| Dynamic Obstacles | 0.1% | 0.1% | 99.93% |
| SimpleCrossing | 5.3% | 5.3% | 99.81% |

The first two columns come from the [512-seed study](QUALITY.md) and the last from
the 6,144 policies trained in groups of 2,048.

FourRooms changes its doorways, start and goal every game. Its policies start no
better than random and learn to win. DoorKey and KeyCorridor start from weights set
by hand to favor useful actions. An untrained DoorKey policy already passes its
published gate of 70% on average. Empty 8 is one empty room with the same goal
every time, so it is close to trivial.

Say these beside any FourRooms number. The policies see a 5×5 patch, their own
position and the way to the goal, which is easier than MiniGrid's usual 7×7 view.
The recipe was tuned for this one game.

## The 60-second target

The original one-million-decision recipe missed it. The published rate at 2,048 policies is 31.8 million
decisions per second, and this run needs 10 billion decisions. These are simple
predictions from the published table, not measurements:

| Task | Predicted seconds, 10,000 policies | Speedup needed for 60 seconds |
|---|---:|---:|
| Empty 8 | 62 | 1.03 |
| SimpleCrossing | 292 | 4.9 |
| FourRooms | 322 | 5.4 |
| Dynamic Obstacles | 327 | 5.5 |
| DoorKey | 407 | 6.8 |
| KeyCorridor | 649 | 10.8 |

A smaller budget would fit but loses learning on every task except Empty 8. Each row
trained 1,024 policies on published seeds with the largest budget that should fit in
60 seconds at 10,000 policies. These runs are exploratory.

| Task | Decisions per policy | Win rate | Published | Won 95+ games | Published |
|---|---:|---:|---:|---:|---:|
| Empty 8 | 500,736 | 100.00% | 100.00% | 1,024 | 1,024 |
| DoorKey | 143,360 | 99.67% | 100.00% | 1,007 | 1,024 |
| SimpleCrossing | 198,144 | 98.29% | 99.80% | 934 | 1,021 |
| Dynamic Obstacles | 174,080 | 94.58% | 99.90% | 969 | 1,023 |
| FourRooms | 178,176 | 81.70% | 99.93% | 236 | 1,023 |
| KeyCorridor | 88,064 | 64.12% | 99.86% | 4 | 1,023 |

Two changes each to DoorKey (shorter horizon, higher learning rate) and
SimpleCrossing (the same two) made the short budget worse.

Only Empty 8 can plausibly finish in under 60 seconds without losing learning.
`make reproduce-10k TASK=empty-8x8` trains it with half the published budget on seeds
3,500,000,001 to 3,500,030,000, checked the same way. By the published rate that takes
about half a minute. Call it a speed check on a trivial task and never the headline.

## Memory

Peak physical footprint in MB from runs of 2,500 decisions per policy, plus a full
evaluation of 100 games each. The prediction multiplies the published footprint per
learner at 2,048 by 10,000.

| Task | 2,048 | 4,096 | 8,192 | 10,000 | Metal at 10,000 | Predicted from the published table |
|---|---:|---:|---:|---:|---:|---:|
| Empty 8 | 715 | 1,377 | 2,704 | 3,290 | 3,243 | 3,502 |
| SimpleCrossing | 1,014 | 1,976 | 3,903 | 4,754 | 4,707 | 4,965 |
| Dynamic Obstacles | 1,014 | 1,977 | 3,903 | 4,754 | 4,707 | 4,964 |
| FourRooms | 1,075 | 2,100 | 4,150 | 5,054 | 5,008 | 7,012 |
| DoorKey | 1,424 | 2,796 | 5,551 | 6,764 | 6,709 | 8,888 |
| KeyCorridor | 1,514 | 2,978 | 5,907 | 7,201 | 7,153 | 9,337 |

FourRooms, DoorKey and KeyCorridor use less than predicted because evaluation now
borrows memory that training is not using. Without that change DoorKey and
KeyCorridor would need 8.6 and 9.1 GB of Metal buffers and would be refused.

Memory pressure stayed normal and swap did not change, with two exceptions, both at
10,000. DoorKey briefly reached the warning level. KeyCorridor reached it too and swap
grew by 373 MB. Other jobs were running on the Mac. Only the four smaller tasks are
comfortable at 10,000 on 16 GB. The official run records footprint, Metal memory,
pressure and swap before, during and after every launch.

## What limited the count

| Limit | Fix |
|---|---|
| A fixed cap of 4,096 learners | Raised to 16,384, the largest count tested below. Larger counts get a clear error |
| 7.5 GB of Metal buffers, set by the trainer | Kept. A run that would not fit now stops before compiling and names the largest count that would |
| Evaluation had its own copy of 112 games and their inputs per policy | It borrows the activation buffer, which every rollout rewrites. This saves 0.17 to 0.19 MB per policy with a 64-step horizon |
| One GPU command evaluated every policy. At 10,000 DoorKey policies the first evaluation would take about 6 seconds by the published rate, which can freeze the display or trip the GPU watchdog | At most 2,048 policies per command |
| Recorded evaluation actions used a 32-bit byte index, which overflows past 2 GB | 64-bit index |
| The count of rollouts per GPU command used a 32-bit product, which can overflow at 16,384 | 64-bit product |

The other index products in the Metal code stay in 32 bits, because the 7.5 GB budget
keeps them under 2³¹. Buffers of 4-byte or larger elements cannot hold more than 1.9
billion of them. The half-precision weights have no more elements than the full ones.
The half-precision pose features are never larger than the derivatives beside them,
so they get at most half the budget. The two half-precision tensors that can hold
more than 2³¹ elements already used 64 bits.

## Checks done while preparing this page

- **Nothing changed at 2,048 or fewer.** The old and new builds gave the same
  weights, games, statistics and whole checkpoints on all six tasks at 1, 512 and
  2,048 learners. The new build also matched all 12,288 published records from the
  first 100,000 decisions of the FourRooms and DoorKey runs at 2,048.
- **Policies are independent.** `python3 bench/learners/tests/independence.py` trains
  10,000 FourRooms policies briefly. All 10,000 weights and optimizer states and all
  160,000 level streams differed, and there were 10,000 separate results. Nine
  policies trained alone and 512 trained as a group had byte-identical checkpoints.
  Changing one policy's optimizer state changed that policy and none of the other
  9,999. The test also passed on Empty 8 at 16,384.
- **Random streams are separate.** [streams.cpp](tests/streams.cpp) uses the trainer's
  own generators. For 16,384 learners it found no repeat among 33.6 million pairs of
  consecutive action draws, 2.0 million stream starts and 10.0 million level streams.
  With one seed repeated on purpose it failed, as it should. Game seeds pack the
  learner, lane, episode and evaluation flag into separate bits, so they cannot
  collide while seeds differ, and the trainer refuses repeated seeds.
- **The whole command works on small runs.** With a stand-in for Farama built from
  this repository's CPU code it confirmed good runs and caught one planted error.

The timings above remain exploratory.
