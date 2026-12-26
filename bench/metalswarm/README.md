# MetalSwarm

MetalSwarm contains two Breakout research projects. Choose the checkout that
matches the question you want to ask.

| Goal | Start here | Trainer |
| --- | --- | --- |
| Try an optimization or inspect the ranked ideas | [Campaign](CAMPAIGN.md) and [hypotheses](ledger/hypotheses.json) | The current commit with each candidate applied separately |
| Test a hardware hypothesis and replay its evidence | [Laboratory](lab/README.md) and [lab results](lab/REPRODUCIBILITY_REPORT.md) | The laboratory records the revision and evaluator for each experiment |
| Reproduce the original scoring study | [Verification guide](VERIFICATION.md), [contract](../../tools/metalswarm/contract.json) and [execution report](REPORT.md) | The historical verification commit with its original release sources |

The candidate patches in [patches/](patches/) are experiments. The default
trainer does not load them. The [campaign dashboard](dashboard.html) and
[lab dashboard](lab/dashboard.html) show historical records. Those results
do not establish a speedup on a new Mac.

## Check the integration

Run these from the repository root in a full clone with Python 3.11 or later.

```sh
python3 -B bench/metalswarm/check.py
```

This checks the submitted hypotheses against the ledger, applies each
patch in check mode, verifies the evaluator lock and confirms the journal
retains every committed event. It replays a temporary copy of the journal
and checks the result bundles, the recorded tables and the frozen
verification runner. Expect the checks to finish with
`"launched": false`. The check uses temporary disk space and leaves the
current checkout, live campaign and saved lab database alone.

The verification runner requires Git commit
`e23aba0475e284b55c7e6a28d782a3a525357268`. If the clone does not contain
it, fetch the verification history before continuing.

```sh
git fetch origin review/metalswarm-verification
```

## Run the tests

```sh
python3 -B -m unittest discover -s bench/metalswarm/tests -v
python3 -B -m unittest discover -s bench/metalswarm/lab/tests -v
python3 -B bench/metalswarm/check.py --test-verifier
```

The last command runs the original verification suite in a temporary local
clone of the pinned commit. It checks that the verification code here is
identical to that revision before running it. Running that suite directly
against the current trainer triggers its baseline guard. Two historical
reader tests also need the original research commit
`1152c7c2b2dc8c345a9c324f2cfcad61ee863277`. A public clone may lack
that object. In that case the suite reports a skip for `ReleaseReaders`.

The [emulator tests](CAMPAIGN.md#checking-an-engine-change-without-a-mac)
need Linux toolchains. The [lab tests](lab/README.md#tests) use platform
sandboxing. Install `jsonschema` for the optional schema comparison. The
SME test needs Clang 20, an arm64 cross toolchain and QEMU. A skipped test
does not verify that platform.

On macOS, Apple Clang 21 can emit a local compiler label in the
`(__LD,__compact_unwind)` section even for a stateless kernel. The archived
evaluator rejects that label as writable data. Affected native lab tests
must pass before using this evaluator for a Mac campaign. See the
[research rules](lab/RESEARCH_CONSTITUTION.md) for changes to the lock.

## Running experiments

For a live campaign use a dedicated full clone. The runners create and
retire experimental worktrees, and the lab can prune stale registrations.
Keep ongoing work and valuable files outside their scratch directories.
Use a fresh lab state directory for new research so the archived journal
and dashboards remain reproducible. See the [campaign guide](CAMPAIGN.md)
and the [evidence protocol](PROTOCOL.md) before collecting measurements.
