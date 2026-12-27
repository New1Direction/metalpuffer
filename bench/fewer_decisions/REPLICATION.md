# FourRooms quality on the integrated trainer

Does the fixed 400,000-decision recipe still pass the paired quality rules after integration into the current trainer?

This is a new comparison. The [original plan](PLAN.md) and [locked result](results/locked.json) are closed.
Neither recipe can be retuned during this comparison.

## Decision before training

Run one shorter arm and one stock control on the same 10,000 fresh seeds, **3,780,000,001 through 3,780,010,000**.
Each arm runs in one process. Use 16 environments per policy, a horizon of 64, two epochs, the relative
goal-aware encoder and a single 32-unit hidden layer. The shorter arm uses the selected settings from
the second search and the stock control uses its published settings for 1,000,000 decisions.
Both play 100 final games per policy. Save the shorter weights and replay their games independently in Farama MiniGrid.

Use the [prior rule](../substrate/SHORTER.md) and [paired bootstrap](../substrate/confirm.py) unchanged.

- At least 9,900 policies in **each** arm must win at least 95 of 100 games. A weak control invalidates the comparison.
- The lower end of the paired 95% interval for the ratio of mean returns must reach 0.98.
- The lower end for the win-rate difference must reach −2 percentage points.
- All 10,000 shorter policies must pass replay. Report the minimum and count below 50 wins for each arm.
- A fault, interrupted attempt, missing policy or missed threshold counts as failure. Never repeat this block.

A failure rejects the claim for this build. This is a quality check only. Time cannot decide the outcome.
Search effort differed, only the shorter arm gets independent replay and both recipes know where the goal is.
This experiment cannot establish a general speedup or a public time to a target score.

## Reproduce on another block

Use an Apple silicon Mac with at least 2.5 GB of free disk and Python 3.11 or newer in the
[pinned MiniGrid environment](../learners/ENVIRONMENTS.md). Set `PYTHONPATH` to the upstream checkout.
The practice command checks the full pipeline with 64 throwaway seeds. It makes no research claim.

```sh
make -j4 metalpuffer
bash bench/learners/reference/build.sh
python3 bench/fewer_decisions/locked.py rehearse
```

Choose a fresh 10,000-seed block and set the shell variable `FIRST` to its first integer.
Claim it before writing it in a tracked file. Record and commit the new block and decision rule first.
Then register the program and plan hashes and start the comparison once.

```sh
python3 bench/substrate/seeds.py claim "$FIRST" 10000 "FourRooms independent replication"
# Commit the new seed declaration and decision rule in this file before registration.
python3 bench/fewer_decisions/locked.py register --first "$FIRST"
python3 bench/fewer_decisions/locked.py run --first "$FIRST"
```

The paired records and verdict go under `results/`. Raw launches stay under `runs/`.
Registration requires a new claim. Starting consumes that claim even if the first launch fails.
