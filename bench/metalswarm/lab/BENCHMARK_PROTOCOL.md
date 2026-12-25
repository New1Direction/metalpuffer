# Benchmark protocol

What happens between a registered claim and a verdict. This file is locked with
the evaluator. For Breakout time-to-700, MetalSwarm's own
[protocol](../PROTOCOL.md) applies, and the laboratory imports its verdicts.

## Life of an experiment

| Step | What is fixed or produced | Where |
|---|---|---|
| Register | claim, evidence, prediction, falsifier, variables, thresholds, sample size, budget, confidence, source hashes | `hypothesis.py` |
| Freeze | machine, commit, evaluator hash, compiler, library, flags, batch size, test level, hash of a secret seed | `director.py` |
| Launch | fresh process pairs, one at a time, each row stored under its hash | `evaluator.py` |
| Decide | verdict from the rows and the frozen plan alone, seed revealed | `rules.py` |
| Verify | raw rows re-analyzed. A supported claim is measured again on new seeds | `verifier.py` |

A stopped laboratory continues an open experiment from its next launch, with the
same seeds. If the machine, evaluator or seed changed meanwhile, the experiment is
abandoned on the record and starts over.

## Timing

- **The clock is outside.** The evaluator writes a line to the benchmark process
  and stops its clock when the reply arrives. A batch lasts at least about 4 ms.
- **The shared cost is taken out.** Waking a process and hearing back costs 0.1 to
  0.2 ms on the Linux machine, the same for both arms, which would pull every ratio
  toward 1. In each block a third process gets an empty request. The least time that
  any of them took in the experiment is subtracted from both arms. The least and not
  the usual, because taking out too much would exaggerate every speedup. If it is more than half
  of an arm's time, the launch is not used. GPU clocks do not see this cost.
- **Warm:** after one unrecorded block, each block times both arms once, in random
  order. A launch's value is the median over blocks of log(baseline / candidate).
- **Cold:** the first call in a fresh process. It is recorded and judged apart, and
  keeps the shared cost, because a first call really pays it.
- **Sustained:** each arm alone, back to back, for a declared time. The value is
  the ratio in the last third, when heat has built up. It can only reject.
- **The unit is the launch.** Every launch gets new processes and new memory pages.
  Batches within a process are not independent and are never counted as samples.
- **GPU time** is used only from protected programs, and only when the outer clock
  agrees that it could have happened.

## Work and correctness

- Inputs are drawn fresh for every batch from a seed the candidate cannot know.
- No two calls in a batch share both inputs, and each has an output of its own, set
  to NaN before the batch. There is no earlier answer to reuse.
- After the batch, every output must be a finite number, and 96 calls picked at
  random are compared with the reference. Answers are scored against inputs that
  the candidate could not reach, so it cannot change the question.
- Both arms must do the same work. For programs, that is the declared number.
- Errors are measured against a float64 reference, in units of u times the sum of
  |a||b|. The worst may not exceed the textbook bound k, or a stricter limit if
  one was declared.
- Typical error must be non-inferior to the baseline's: the upper bound of the
  ratio stays under a declared margin, by default 1.5. This is what stops a
  candidate from buying speed with precision.
- Metal programs prove their work from data the GPU wrote.

## Candidates

A kernel is one C file. It may include the listed headers and call math and BLAS.
Inline assembly, writable static data, constructors, outside symbols and build
directives are refused, first in the source and then in the object file, where any
kind of symbol not known to be harmless is refused. It runs in a sandbox without a network, with the laboratory's state hidden. No sandbox,
no run.

A candidate that breaks a rule is **invalid**. That says nothing about its claim.
So is one that compiles to the same machine code as an experiment that already has
a verdict.

A **baseline** is a protected file or a candidate already verified on the same kind
of machine. Beating a slow kernel proves nothing.

A failure of the machine, the sandbox, a protected program or the baseline settles
nothing. The experiment stops without a verdict.

## Disturbed launches

A launch is left out of the timing if other programs used more than 15% of the
machine's CPU time, or if macOS reported thermal pressure or swap grew by 256 MB.
For Metal programs, so does more than 20% foreign GPU time. It still counts for
correctness. Fewer than three quarters of the planned launches undisturbed means
inconclusive. The rule does not look at the result.

## Verdicts

| Verdict | Condition |
|---|---|
| refuted | the candidate crashed or was wrong, its error or a cold regression is shown to exceed its limit, the gain does not last, or the speedup's upper bound is below the prediction |
| supported | the speedup exceeds the predicted minimum at this test's level, and nothing above applies |
| inconclusive | anything else |

Bounds are one-sided at 95%, from Student's t over launches.

## Many tests

Each kind of machine has one endless sequence of confirmatory tests. Test number
i runs at level 0.05 x w(i) x (1 + confirmed discoveries so far), with weights
w(i) proportional to i^-1.6 that sum to one. This is the LOND procedure, which
controls the false discovery rate at 5% when the tests are independent or
positively dependent. Only a confirmed claim of at least 2% raises later levels. A test uses its share up when it is frozen, whatever comes
out. Breakout campaigns use their own level of 0.05 / 8.

## The second opinion

The verifier is a separate process with its own driver, analysis and arithmetic:
one busy process at a time, its own measure of the shared cost, whole runs instead of interleaved blocks, normal
instead of uniform inputs, exactly rounded sums on outputs sampled from every
timed batch, and a sign-flip randomization test. It confirms only if three quarters
of its launches were undisturbed and its own lower bound exceeds the predicted
minimum at 5%.

It shares the compiler call, the sandbox and the C host program with the
evaluator. A fault there would fool both. `tests/` attacks those parts with
planted cheats.

## Controls

- **A/A.** Before a campaign times anything, one kernel is compared with itself
  over 30 launches. It passes only if two one-sided tests show a difference below
  3%. A new machine or evaluator needs a new control.
- **Planted cheats.** The tests hold kernels that skip work, reuse answers, change
  their inputs, lose precision, hide state, crash or hang. Each must be caught or
  gain nothing. Two of them are exploits that a hostile review found in the first
  version of this instrument, where they were wrongly verified.

## What this cannot show

- Every call writes fresh memory. That adds 0.1 to 0.2 ms to a matrix batch, and it
  stays in, because an empty kernel overstates it by three to five times: a real
  kernel overlaps those writes with its work. Speedups are therefore understated by
  a few percent. A planted effect of 2 is measured as about 1.93.
- The bounds cover variation from launch to launch and nothing else. A different
  way of timing can move the ratio by more than their width, which is why the
  verifier's number is published beside the first one.
- Alignment of hot loops is fixed when an arm is compiled. Both arms get the same
  flags, but a layout effect of a few percent can pass for a gain, so a claim
  under about 5% deserves a repeat after a rebuild with different surroundings.
- A microbenchmark says nothing about a training run until that run is measured.
- One machine is one machine.
- The checks look at answers. A kernel that reads or writes beyond its arguments
  could still share work between calls in ways nobody has thought of. A person or
  the integrity agent reads a winning kernel before its result is used.
