---
name: metalswarm
description: Run one cycle of the MetalSwarm research loop for this repository's Breakout time-to-700 record - collect evidence-backed hypotheses from the six research agents, rank them, test what can be tested, and feed the outcome back. Use when asked to continue the campaign, find new optimizations, or act on campaign results.
---

# MetalSwarm

One cycle turns evidence into hypotheses, hypotheses into experiments, and
results back into evidence. Read `bench/metalswarm/PROTOCOL.md` first. It is
the contract for every agent and experiment.

## Cycle

1. **Read the state.** `python3 bench/metalswarm/ledger.py rank`, and
   `python3 bench/metalswarm/campaign.py status DIR` for the newest campaign
   under `bench/metalswarm/runs/`. If neither has changed since the last cycle,
   say so and stop.
2. **Research in parallel.** Start the `metalswarm-*` agents whose area has new
   results or no open hypothesis, at most three at a time. Give each one its
   area's verdicts so far. Each has a budget of 12 searches and returns what it
   verified plus the gaps. Drop a stalled agent and move on.
3. **Check, then merge.** `ledger.py merge` finds every quote in the file it
   cites and refuses the batch if one is missing. Read the evidence of the top
   five yourself: a real quote can still fail to support the claim. Record
   duplicates, refuted ideas and rule conflicts in `ledger/rulings.json`. Never
   edit an agent's own numbers.
4. **Test learning claims on the twin.** Write the spec and its rule before
   running it. `twin/cohort.py run SPEC` works on any machine and counts
   decisions, not time. Confirm on fresh seeds. A twin result changes a
   hypothesis' confidence. It never verifies one.
5. **Test time claims on the Mac.** Add the change to `experiments.json`, with a
   patch in `patches/` if it needs code, commit, and run
   `campaign.py start bench/metalswarm/runs/NAME`. One campaign at a time. Do
   not use the Mac, build, or run agents on it while the campaign is timing.
6. **Close the loop.** `campaign.py verify DIR` must print OK before a result is
   used. Then update rulings, rebuild the dashboard, and report what was
   verified, what was rejected and why, and what remains.

## Rules

- "Verified" is what `campaign.py status` calls verified. Nothing else is.
- Report the interval and the number of pairs with every gain. State the
  machine it was measured on.
- Never change the environment, rewards, seeds, evaluator or clock. If an idea
  needs that, put it to the owner as a question.
- A failed launch, a rejected idea and a noisy night are results. Keep them.
- Do not add savings from different hypotheses. Combine the changes and
  measure the combination.
