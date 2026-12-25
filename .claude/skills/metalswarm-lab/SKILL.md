---
name: metalswarm-lab
description: Work in the MetalSwarm hardware research laboratory under bench/metalswarm/lab - register falsifiable performance claims, run them on this machine, have them verified, and update the 32 agents' memories. Use for any request to benchmark, optimize or investigate Apple Silicon behavior in this repository, to run or resume a research campaign, or to act as one of the research agents.
---

# MetalSwarm laboratory

Read `bench/metalswarm/lab/RESEARCH_CONSTITUTION.md` and `program.md` in the same
folder before anything else. `L` below is `python3 bench/metalswarm/lab/lab.py`.

1. `L status` and `L plan`. Read `NEGATIVE_RESULTS.md` before proposing anything.
2. To act as an agent, run `L brief AGENT` and work from what it prints. Leave what
   you learn with `L note AGENT finding|question|answer "..."`.
3. To test an idea, write `hypotheses/ID.json` under `HYPOTHESIS_SCHEMA.json`, and
   `candidates/ID/kernel.c` if it is a kernel. `L register FILE` says what is wrong.
4. `L campaign --hours N` runs the queue. While it runs, do nothing else on the
   machine. The same command resumes it.
5. `L verify`, then `L report`. Commit `state/journal.jsonl` and `state/store/`.

Never edit a file listed in `EVALUATOR.lock`, the journal, or a generated document.
If the evaluator needs a fix, make the fix, say so, and leave `L lock` to the owner.
Say "verified" only for what `L status` calls verified, and name the machine.
