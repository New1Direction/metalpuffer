# The MetalSwarm laboratory

A research system that stays switched on: it registers claims before testing them,
runs one experiment at a time on real hardware, has a second program check every
positive result, and remembers everything, the failures included.

The archived campaign ran on Linux. Its reports and bundles retain the
original evaluator versions. The [reproducibility report](REPRODUCIBILITY_REPORT.md)
describes the last archived run under `1d65751c3b053861`. The current
[evaluator lock](EVALUATOR.lock) records the subsequent Mac compiler fix
in `604579785c392148`. The Mac tests check correctness. A new campaign is
needed for measurements on Apple hardware.
[What was found so far](VERIFIED_DISCOVERIES.md) · [What failed](NEGATIVE_RESULTS.md) ·
[How far to trust it](REPRODUCIBILITY_REPORT.md) · [Dashboard](dashboard.html)

## Use it

Use Python 3.11 or later for the [integration checks](../README.md#check-the-integration).
macOS needs the Xcode command line tools. Linux needs clang, OpenBLAS and
bubblewrap.

Check the archived record offline from the repository root.

```bash
python3 -B bench/metalswarm/check.py
```

For new experiments, use a dedicated full clone and a fresh state directory.
The commands below run real benchmarks. Keep the printed directory for
resuming that study.

```bash
set -euo pipefail
state=$(mktemp -d "$HOME/metalswarm-state.XXXXXXXX")
printf '%s\n' "$state"
python3 bench/metalswarm/lab/lab.py --state "$state" init
python3 bench/metalswarm/lab/lab.py --state "$state" bench
```

Run research for up to 24 hours. To resume, use the same state directory.

```bash
python3 bench/metalswarm/lab/lab.py --state "$state" campaign --hours 24
python3 bench/metalswarm/lab/lab.py --state "$state" verify
```

`lab.py --help` lists the rest. [program.md](program.md) says what to aim at.

## The target Macs

| Name in the record | Mac | Model identifiers |
|---|---|---|
| `mac-mini-m4` | Mac mini, base M4 | Mac16,10 |
| `macbook-air-m4` | MacBook Air, M4 | Mac16,12 and Mac16,13 |
| `macbook-air-m3` | MacBook Air, M3 | Mac15,12 and Mac15,13 |

`TARGETS` in `evaluator.py` is the only list. Chip and model must both match, so an
M4 Pro mini is not `mac-mini-m4`. Each target has its own verdicts, verified
baselines, A/A control, test levels and machine time. A result on one says nothing
about another, the same chip included. Any other machine still works and gets a name
made from its platform, model and chip.

A withdrawal is about the claim, so it holds on every target. `lab.py init` carries
the withdrawals in the committed record into a new one.

Two Macs cannot add to one journal at the same time, because each line carries the
hash of the line before it and two copies cannot be merged. Give each Mac its own
`--state`, or commit the journal on one before the other starts.

`evaluator.py` is locked. After changing the list, the owner runs
`lab.py lock "why"` and commits the lock with the journal.

## How a claim becomes a fact

```
hypothesis   registered with its falsifier, thresholds and sample size
   |
frozen plan  machine, evaluator, sources and a hidden seed, all hashed
   |
launches     fresh process pairs, random order, outside clock, every output checked
   |
verdict      from the rows and the plan alone
   |
verifier     separate process, separate code, new seeds
   |
journal      supported, refuted or inconclusive, for this kind of machine
```

## Parts

| File | Job |
|---|---|
| `lab.py` | the command line |
| `record.py` | hash-chained journal, artifact store, SQLite index rebuilt from the journal |
| `hypothesis.py`, `HYPOTHESIS_SCHEMA.json` | what may be registered |
| `director.py` | leases, budgets, scheduling, experiments, agent memory |
| `evaluator.py`, `programs/`, `baselines/` | the locked instrument and the five benchmarks |
| `rules.py` | verdicts and error rates |
| `verifier.py` | the second opinion |
| `adapters.py` | the trainer, MiniGrid populations and MetalSwarm's Breakout campaign |
| `researcher.py`, `AGENT_REGISTRY.json` | 32 agents, each a memory that a session can resume |
| `report.py` | generated documents, dashboard and bundles |
| `state/` | the record itself |

It reuses MetalSwarm's event log, worktrees, host checks, evidence checker,
campaign runner and page style. The five benchmarks are Metal dispatch and
synchronization, GPU with Neural Engine with matrix unit, shape-specialized matrix
products, shader register pressure, and memory by working set.

## Another repository's hypotheses

Private evidence stays private: keep both the hypothesis pack and the record in the
other repository.

```bash
python3 bench/metalswarm/lab/lab.py --state ../other/research/state register --pack ../other ../other/research/hypotheses/*.json
```

## Tests

```bash
python3 -m unittest discover -s bench/metalswarm/lab/tests
```
