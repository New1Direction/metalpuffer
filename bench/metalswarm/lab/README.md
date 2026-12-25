# The MetalSwarm laboratory

A research system that stays switched on: it registers claims before testing them,
runs one experiment at a time on real hardware, has a second program check every
positive result, and remembers everything, the failures included.

**It has not run on a Mac.** It was built and proved on a Linux machine, where the
CPU experiments are real and are labelled with that machine. The Metal, Neural
Engine and SME programs have been compiled or type-checked and never executed.
[What was found so far](VERIFIED_DISCOVERIES.md) · [What failed](NEGATIVE_RESULTS.md) ·
[How far to trust it](REPRODUCIBILITY_REPORT.md) · [Dashboard](dashboard.html)

## Use it

macOS needs the Xcode command line tools and Python 3.10. Linux needs clang,
OpenBLAS and bubblewrap. No Python packages.

Describe this machine with the five benchmark programs:

```bash
python3 bench/metalswarm/lab/lab.py bench
```

Run research for up to 24 hours. Interrupt it and run it again to continue:

```bash
python3 bench/metalswarm/lab/lab.py campaign --hours 24
```

Check the whole record:

```bash
python3 bench/metalswarm/lab/lab.py verify
```

`lab.py --help` lists the rest. [program.md](program.md) says what to aim at.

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
