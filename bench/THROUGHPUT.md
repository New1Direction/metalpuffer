# Throughput

Training speed on our own small games and on MiniGrid. These numbers were in the
README. They moved here because each one fails at least one of the
[benchmark rules](../BENCHMARK_RULES.md). They are still measured results, and the
linked studies have the raw data.

Machine: Mac mini with a base M4, 10 GPU cores and 16 GB of memory.

## Squared, Duel Arena and Mini Breakout (built-in)

FlashPPO splits each minibatch between the CPU and GPU. The first study compared it
with [the previous trainer](https://github.com/New1Direction/metalpuffer/commit/cb1ab54ebbcdaca7097742d92f1cc468cf8b2299).
A later check ran 48 fresh pairs of the current engine and the one before it.

| Game | Previous trainer | FlashPPO, first study | FlashPPO, later 48-pair check | Learner's own rate, later check |
|---|---:|---:|---:|---:|
| Squared | 32.96M | 63.71M (3 runs) | **58.6M** | 58.6M |
| Duel Arena self-play | 38.02M | 66.80M (48 runs) | **63.4M** | 31.7M |
| Mini Breakout (built-in) | 27.34M | 49.06M (3 runs) | not rerun | 49.06M in the first study |

All figures are median steps per second. Use the later check when you need one
number. In Duel Arena half the steps belong to a frozen opponent, so the learner
trained on 33.40M steps per second in the first study and 31.7M in the later one.

| Game | Settings in the first study | Time | Result |
|---|---|---:|---|
| Squared | 16,384 games × 16 steps, 400M steps, 1 minibatch | 6.28 s | Return 0.925 |
| Duel Arena self-play | 8,192 × 16, 300M steps, 2 minibatches | 4.49 s | Mean Elo 1766, no NaNs in 48 seeds |
| Mini Breakout (built-in), tuned later | 3,840 × 24, 44M steps, 1 minibatch | 0.881 s | Return 20.572, lowest 20.201, at 50.01M steps per second |

Against the previous trainer the first study found 1.93× on Squared, 1.76× on Duel
Arena and 1.79× on Mini Breakout (built-in), which ran for 240M steps in that
comparison.

**Why these aren't in the README.** They are our own games or very small ones
(gate 1), and they are speeds without a target score (gate 2). Two rows had three
runs (gate 3).

Sources: [first study](RESULTS.md), [48-pair check](flash_regression/README.md),
[self-play study](logs/h2h-b48/README.md).

### Later CPU updates

With `MP_CPU_LAG=1` the CPU finishes part of the first minibatch one iteration
late. Duel Arena reached 76.39M steps per second, 38.20M for the learner. In paired
games it scored 46.93% against the previous trainer, compared with 49.67% for the
default, counting draws as half. The study could not rule out weaker play, so this
is off for self-play.

### Mini Breakout (built-in) to a return of 20

A [tuned command](BREAKOUT_UNDER_1S.md#reproduction) cut median training time from
4.89 s to 0.881 s over ten cold runs, all above a return of 20, with a worst time of
0.8945 s. Ten warm runs had a median of 0.905 s. This game has 37 inputs and 32
bricks. It is not PufferLib's Breakout, so the times can't be compared.

## MiniGrid Empty 8×8

The [scaling study](learners/experiments/CAPACITY.md) reached 176.16 million
decisions per second with 1,024 policies and 173.87 million with 2,048. **Empty 8×8
uses a lookup table of positions that skips repeated work, and it has only one
starting board.** The rates leave out setup and evaluation, and each is the median
of three launches.

**Why it isn't in the README.** The lookup table makes the rate unusual for this
trainer. FourRooms, which has random layouts and no lookup table, ran at 31.84
million with 2,048 policies.

## MiniGrid with 512 policies on 16 tasks

Training 512 policies together gave the same result as training each one alone.

| Check | Result |
|---|---:|
| Task quality checks at 100,000 and 1,000,000 decisions | 32 of 32 passed |
| Paired checkpoints with matching records | 57,344 of 57,344 |
| Policies that met their task's target | 8,173 of 8,192 |

Some recipes start from weights that favor useful actions. **DoorKey's untrained
policies already return 0.44, against 0.01 for random play and 0.98 after
training.** KeyCorridor, Memory, RedBlueDoors and Obstructed Maze also start above
random play. [All untrained scores](learners/QUALITY.md#lower-tail-and-controls) ·
[Replication](learners/experiments/REPLICATION.md)

## Metal on the GPU and JAX on the CPU

A [separate study](learners/controls/POPULATION.md) trained the same full-board
tasks with MetalPuffer on the GPU and with NAVIX PPO in JAX on the CPU, using shared
game code. Both met all six average win targets at one million decisions per policy.
Four tasks passed the paired quality test in both directions. Metal against JAX was
inconclusive on DoorKey and KeyCorridor. At 100,000 decisions only Empty 8×8 passed
in both directions.

**Why it isn't in the README.** It compares a GPU with a CPU, and each setup ran
once (gates 3 and 4). [Check the scores and intervals](learners/controls/README.md).

## Earlier Breakout studies

- A [two-layer study](looped_m4/README.md) of PufferLib's Breakout took 2.7495 s to
  reach 700, with a different clock and stopping rule.
- A [comparison with PufferLib 5.0 on an RTX 5090](cross-platform/RESULTS.md) found
  that **PufferLib trained faster and scored higher**: 819 against 141 with each
  side tuned, and about 14 times the speed on the matched workload. The M4 used an
  older recipe. A [later audit](head_to_head/RESULTS.md) explains why those timings
  can't be set beside newer M4 results.
