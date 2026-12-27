# FourRooms replication on the integrated trainer

The 400,000-decision recipe met the [registered quality rules](REPLICATION.md) on 10,000 new paired seeds.
**One shorter policy won no games.** Keep the stock training recipe as the default.

This comparison used the source at [678b3cc0](https://github.com/New1Direction/metalpuffer/commit/678b3cc01748dbae03d41a0673af099ea4e432e2)
on a base M4 with 16 GB of memory. Each policy played 100 scored games. Both recipes receive the goal
position. Only the shorter recipe was tuned for a short budget and independently replayed here.

| Measure | Stock control | Shorter |
|---|---:|---:|
| Decisions per policy | 1,000,000 | 400,000 |
| Policies winning at least 95 games | 9,997 | 9,992 |
| Policies winning fewer than 50 games | 0 | 1 |
| Minimum wins | 93 | 0 |
| Mean return | 0.817522 | 0.819984 |
| Games won | 99.9365% | 99.9574% |

The paired 95% interval for the ratio of mean returns was 1.00264 to 1.00336. Its lower end cleared 0.98.
The win-rate difference spanned −0.0055 to +0.0402 percentage points. That clears the −2 point floor
and includes zero. Farama agreed on every action and outcome of 1,000,000 shorter-arm games, covering
19,997,020 decisions. Each of the 10,000 saved states had distinct weights and optimizer state.

## The failure at seed 3,780,007,122

This policy reached the goal in five of 4,000 training episodes. All 100 final games timed out.
The control won all 100 games on that seed. Both completed their full budgets without a trainer fault.
The independent replay matched the failure. The data establish that the shorter run can fail badly
on an individual seed, even when its average and the preset pass criteria look good.

## Check the evidence

[Paired rows](results/fourrooms-400k-vs-1m-3780000001.csv.gz) ·
[Machine record and verdict](results/fourrooms-400k-vs-1m-3780000001.json) ·
[Original study](README.md)

Run `python3 bench/fewer_decisions/audit.py` with NumPy installed. It checks each archive's digest,
recomputes scores and bootstrap intervals, and verifies the recorded decision. It relies on the recorded
replay counts. It does not retrain the policies or run Farama. The [replication instructions](REPLICATION.md)
explain how to run a new comparison.

## Limits

Both readings showed 352,646,594 bytes of swap, above the quiet-machine ceiling of 100,000,000.
This run cannot qualify a time. These quality results apply to one tuned task and one machine.
