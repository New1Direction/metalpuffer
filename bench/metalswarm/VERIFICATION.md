# MetalSwarm verification on the base M4

MetalSwarm coordinates local Breakout research outside the native trainer. The [execution report](REPORT.md) distinguishes the evidence already collected from the work that still needs an accessible M4 GPU. The [contract](../../tools/metalswarm/contract.json) specifies the trial, timing endpoints and statistical gates.

## Choose the pinned checkout

The original verifier requires its release trainer and the exact engine tree
recorded in [manifest.json](manifest.json). The integrated checkout uses a
newer trainer. Start with the offline check from the repository root.

```bash
python3 -B bench/metalswarm/check.py --test-verifier
```

For all commands below, use a separate checkout of the verification revision.
If you already have one, first check its commit and working state. To create
a new one from a full clone with the [verification history](README.md#check-the-integration),
choose an unused directory.

```bash
git worktree add --detach ../metalpuffer-verification e23aba0475e284b55c7e6a28d782a3a525357268
cd ../metalpuffer-verification
./bench/metalswarm/Launch\ MetalSwarm.command --validate-only
```

Confirm the output includes `"launched": false`. Validation checks the command
and pin. It does not start training or establish a performance result.
Historical audit commands also need their original inputs. Private evidence
and model weights are not included with the repository.

## Start a live campaign

Use a macOS login session with a base M4, Metal access, Python 3.11 or later, Apple command line tools and a local model. The dashboard binds only to loopback. The launcher uses the existing Git object database and performs no downloads, pushes, merges or changes to OS protections. The working tree must contain the committed engine and unmodified reference sources.

```bash
./bench/metalswarm/Launch\ MetalSwarm.command
```

This is equivalent to the following command.

```bash
python3 -B -m tools.metalswarm start --agents 32 --hours 24
```

The default lab is `~/MetalSwarm-lab/campaign`. The live address is [127.0.0.1 on port 8765](http://127.0.0.1:8765/) after the service binds. Startup reports supervisor readiness separately from fleet readiness. Look for actual decisions, completed jobs, reviewed experiments and a recorded start time. Neither a process ID nor registration counts as a running campaign.

Without a model path, the default backend tries the local macOS Foundation Models framework and then the installed met4L CPU runtime. Passing an existing GGUF path with `--model` selects llama.cpp. Generation must work. A framework availability flag is insufficient. For a locally installed instruction-tuned coding model in GGUF format, set `MODEL` to its existing absolute path and use the direct llama.cpp adapter.

```bash
./bench/metalswarm/Launch\ MetalSwarm.command --backend gguf --model "$MODEL"
```

The GGUF adapter expects llama.cpp headers and libraries in `/opt/homebrew`. The met4L adapter expects a local checkout at `~/met4L`, the strip-resident DeepSeek-V2-Lite Q4 weights and expert shard under `/Volumes/Untitled/met4l_streaming`, and a local tokenizer. Override those locations with `--backend met4l --met4l "$CHECKOUT" --model "$WEIGHT_DIR" --tokenizer "$TOKENIZER_JSON" --tokenizer-python "$PYTHON_WITH_TOKENIZERS"`. No model endpoint or remote provider is supported. The met4L adapter streams the original expert file. A slow drive can make this impractical. The measured decoder tests in the report do not establish agent competence.

On a host with sufficient available memory the external-file decoder uses a bounded, in-memory cache of up to eight experts per layer. It clears request history before every independent prompt and reports the traffic per call. No research answer is cached.

With sufficient free disk space, `--backend met4l --stage-experts` copies the expert shard into an anonymous temporary file under the private lab and verifies both digests. The campaign requires 7 GiB of free space after the copy. It releases the file on exit or freeze. The system also reclaims it if all holders crash. The default reads directly from the external volume.

For another independent study use a new private directory via `--root` and, if necessary, another loopback `--port`. Use the same root on subsequent commands. Resume preserves the existing model and deadline.

### Check local model suitability separately

The archived lab contains four measured cases covering profiling, implementation, integration and review. This optional command builds a direct adapter and prompts a local model. It needs the original historical inputs in `~/MetalSwarm-lab` and a fresh output location. It does not run the pilot or start the clock.

```bash
check=$(mktemp -d "$HOME/MetalSwarm-model.XXXXXXXX")
python3 -m tools.metalswarm assess-model "$check/roles" --backend gguf --model "$MODEL"
```

Use `--backend met4l` with the same optional paths as the launcher for the installed CPU decoder, or `--backend apple` for the on-device system model. For a separate met4L diagnostic, the optional `--interview` mode issues each question individually and retains the raw generated fields and token IDs. The staging option `--stage-experts` requires at least 10 GiB of additional disk space during this check. Invalid outputs cause a nonzero exit. A clean exit covers the automated checks only. Inspect the actual responses and tests in `observations/journal.sqlite3` and the timings in `observations/result.json`. A valid diagnostic earns no agent or campaign credit.

The second, field-by-field test on this Mac used the following invocation in its own directory. Its exit code was 2. All four answers failed substantive review.

```bash
check=$(mktemp -d "$HOME/MetalSwarm-model.XXXXXXXX")
python3 -m tools.metalswarm assess-model "$check/field" --backend met4l --interview --stage-experts
```

For the final evidence worksheet, inspect or repeat the met4L challenge from the same local evidence directory. The replay below checks actual response fields against raw tokens with an independent tokenizer and does not invoke the model.

```bash
python3 -B - <<'PY'
from pathlib import Path
from tools.metalswarm.local.worksheet import audit
lab = Path.home() / "MetalSwarm-lab"
print(audit(lab, lab / "records/worksheet", redecode=True))
PY
```

To repeat generation in a fresh output directory, call `tools.metalswarm.local.worksheet.run(lab, out)` with `pathlib.Path` arguments. The run requires the staged met4L inputs and model manifest used for the interview.

## Inspect and control

Run commands from this checkout.

```bash
python3 -m tools.metalswarm doctor
python3 -m tools.metalswarm status
python3 -m tools.metalswarm status --json
python3 -m tools.metalswarm pause
python3 -m tools.metalswarm resume
python3 -m tools.metalswarm report
python3 -m tools.metalswarm done
```

To end a campaign permanently, use `python3 -m tools.metalswarm stop`. Pause takes effect at a safe boundary. Stop cannot be undone. Neither action resets the original wall-clock deadline. If this login session or computer is interrupted, use `resume` after it is available again. A detached outer monitor replaces a crashed watchdog. Only the worker it owns can renew a job lease. The supervisor uses a process-scoped sleep assertion when available. It does not install a login item or a boot service.

For the evidence from this execution, use the following commands. This lab is deliberately separate from the live campaign.

```bash
python3 -m tools.metalswarm verify-lab
python3 -m tools.metalswarm audit-cpu-clocks "$HOME/MetalSwarm-lab/records"
python3 -m tools.metalswarm status --root ~/MetalSwarm-lab/inspection
python3 -m tools.metalswarm report --root ~/MetalSwarm-lab/inspection
```

`verify-lab` checks the private index, the raw files, the CPU handoff, all tables and the frozen builds. `audit-cpu-clocks` is an independent calculation from the 156 stored scoring clocks, game files and lockstep records. Neither runs a trainer. The saved dashboard includes a selector for each CPU comparison and a disclosure with the timings for every included policy.

The local patch `~/MetalSwarm-lab/MetalSwarm.patch` is relative to the pinned release. From a separate clean checkout at that exact SHA, `git apply --check ~/MetalSwarm-lab/MetalSwarm.patch` validates the patch. Use the existing committed engine worktree to launch the campaign. The private lab contains the underlying evidence and is excluded from the patch.

The saved browser view at `~/MetalSwarm-lab/inspection/dashboard.html` is read-only. The live view also supports pause, resume and terminal stop. It uses the same SQLite journal as the CLI. Snapshot cards and historical charts retain their provenance. Never use the historical chart as evidence of new training.

## Reproduction and audit

The engine checks out `76994db9dfac494f68de962498444a833a1a05c3` and verifies tree `0582f584342bf54aaf8e202389a5173210f25e51`. For manual reproduction only, run the following from a separate clean baseline checkout on an idle Mac while MetalSwarm is stopped. Builds precede timing. Seed 42 is for development only.

```bash
set -euo pipefail
scratch=$(mktemp -d "${TMPDIR:-/tmp}/metalswarm.XXXXXXXX")
bash bench/learning/check_m4.sh "$scratch/baseline"
python3 bench/learning/run_one.py 42 "$scratch/replay" --preset gpu-short
```

The historical studies require Git objects `1152c7c2b2dc8c345a9c324f2cfcad61ee863277` and `4ab252af0f919161a65938949ba0d90431fb90c9`. The following commands run locally on a fresh output path. They rebuild the judge, verify the 30 short policies and then replay the remaining 40 published exports. The 10 consecutive launches stay separate. All timings here cover CPU evaluation on existing exports only.

```bash
set -euo pipefail
work=$(mktemp -d "$HOME/MetalSwarm-cpu.XXXXXXXX")
python3 -m tools.metalswarm audit-gates > "$work/historical-gates.json"
python3 -m tools.metalswarm audit-cold "$work/old-first-launches"
python3 -m tools.metalswarm audit-prior "$work/old-cpu-study"
python3 -m tools.metalswarm cpu-study "$work/study"
python3 -m tools.metalswarm replay-published "$work/study" "$work/complete" --prepare-only
python3 -m tools.metalswarm replay-published "$work/study" "$work/complete" --resume-pending --timeout 7200
python3 -m tools.metalswarm replay-published "$work/study" "$work/complete" --audit-only
python3 -m tools.metalswarm drill "$work/study/published/42" "$work/drill"
```

### Scoring controls and ablations

Run timed diagnostics with no other controlled work on the Mac. The order of both arms is fixed before launch. Every timing includes evaluation, encoding, writing and hashing, followed by a separate frozen split/unsplit and policy audit. The three four-arm experiments use a balanced order on successive disjoint groups of eight historical policies. The first tests the sparse encoder and projection independently. The second varies the number of active slots per worker. The third crosses four and eight slots with one generated projection schedule. The instrumentation in `trace-assignments` records actual worker assignments, reports no clocks and reconstructs every occupancy count independently.

```bash
python3 -m tools.metalswarm score-archive "$work/study" "$work/scorers" --count 30 --timeout 28800 --scorers-only
python3 -m tools.metalswarm audit-scores "$work/study" "$work/scorers" --conditions
for series in mechanisms width joint
do
  python3 -m tools.metalswarm cpu-attribution "$work/study" "$work/$series" --series "$series" --count 8 --timeout 7200
  python3 -m tools.metalswarm cpu-attribution "$work/study" "$work/$series" --series "$series" --audit-only
done
python3 -m tools.metalswarm trace-assignments "$work/study" "$work/width" "$work/census"
python3 -m tools.metalswarm trace-assignments "$work/study" "$work/width" "$work/census" --audit-only
```

After an idle timeout, a `cpu-attribution` run can continue from its original plan using `--resume-pending --timeout 7200`. It verifies the retained measurements and refuses any attempted or interrupted slot. To obtain original-queue stage profiles on a new archive comparison, omit `--scorers-only`. If all its pairs completed before an idle timeout, `finish-profiles` can run the remaining probes in a fresh directory.

### Give the Mac to another benchmark

Run `python3 -m tools.metalswarm quiet-check` for a single readiness check. Add `--wait 120` to retry for up to two minutes. The command inspects the three local locks and requires two consecutive qualifying samples. CPU must be at most 20%, GPU at most 10% at both ends, thermal state nominal, available memory at least 1,200 MiB, free space at least 3 GiB and swapouts zero. A pressure warning also blocks the check. Unknown pressure is shown as null. Exit 0 means both samples passed. Exit 2 records blocking reasons. The locks are released on return. This cannot guarantee a quiet interval for a later launch or stop outside workloads.

Use `pause` for a live campaign. Standalone diagnostics exit at a safe boundary when you request a pause. Use `OUT` for the study's output directory. The first command writes a request, which the worker acknowledges after the current export or clock and its associated checks. Confirm the worker exited before timing another process. Repeating this command shows the acknowledgement.

```bash
python3 -m tools.metalswarm pause-diagnostic "$OUT"
```

Once the Mac is free, clear the request and run the same original diagnostic command with `--resume-pending`. Clearing the request alone starts nothing. For example, if `OUT` is the output of the 30-pair CPU comparison above, use the following commands.

```bash
python3 -m tools.metalswarm pause-diagnostic "$OUT" --clear
python3 -m tools.metalswarm score-archive "$work/study" "$OUT" --count 30 --timeout 28800 --scorers-only --resume-pending
```

This works for `cpu-study`, `recheck-physics`, `replay-published`, `replay-exports`, `check-fusion`, `cpu-attribution`, `trace-assignments` and `score-archive --scorers-only` after the schedule is sealed. For replay commands use `--resume-pending` in place of `--prepare-only`. Idle timeouts on a score-only pair also allow `--resume-pending`. The immutable checkpoint preserves every recorded first arm, the corresponding file hashes and all resource readings. A terminal failure, a changed engine, a changed input or an unrecorded measurement blocks the resumption.

### Recheck the failure and repair

The earlier branch produced a local archive of 330 exports. Its original measurements remain sealed, including three failed comparisons before the early stop. The archive and the two frozen studies in `~/MetalSwarm-lab/records` are inputs to the commands below. The local zip digest is `1aaacf8588179282bc1637f526461b5cc26aeb876628d506ab80304c407afa57`. Its metadata field `logged_updates` counts rollout rows. There are four optimizer updates per full-budget rollout.

```bash
raw="$HOME/MetalSwarm-lab/records"
python3 -m tools.metalswarm explain-collision "$raw"
python3 -m tools.metalswarm recheck-physics "$raw" "$raw/repair" --audit-only
python3 -m tools.metalswarm check-fusion "$raw" "$raw/fusion" --audit-only
```

To repeat the new scorer checks against the same archived inputs, use new paths. The frozen study revalidates the original prefix and all failed receipts. It compares the original queue with the stored episodes, preserves both versions of every disagreement and checks all 400 exports against the frozen output. A new directory does not change any earlier verdict.

```bash
python3 -m tools.metalswarm recheck-physics "$raw" "$work/physics" --prepare-only
python3 -m tools.metalswarm recheck-physics "$raw" "$work/physics" --resume-pending --timeout 32400
python3 -m tools.metalswarm recheck-physics "$raw" "$work/physics" --audit-only
python3 -m tools.metalswarm check-fusion "$raw" "$work/fusion" --timeout 7200
python3 -m tools.metalswarm check-fusion "$raw" "$work/fusion" --audit-only
```

The `replay-exports` command checks agreement with the earlier archived *scorer* output. It will flag actual differences in that output. Do not use its result to override a frozen-reference failure. The repair study uses each policy's independently regenerated frozen games and labels the earlier scorer as disqualified.

For archive integrity alone, run `python3 -m tools.metalswarm audit-archive "$work/archive"`. To reproduce a real development experiment after it exists, set `ID` to its ledger ID and use `python3 -m tools.metalswarm replay --experiment "$ID"`. Replays require a clean checkout of the recorded candidate commit and a known development seed. They have a separate journal and cannot repair failed launches.

To independently audit a final export, set `TRIAL` to its absolute trial directory, `SEED` to its training seed and `AUDIT` to a new absolute output folder. Work in the frozen reference checkout with its original CPU build. Keep the audit outside the primary timer.

```bash
set -euo pipefail
mkdir "$AUDIT"
python3 bench/head_to_head/evaluate.py --policy "mpw:$TRIAL/net.mpw" \
  --hidden 32 --layers 1 --episodes 1024 --seed "$((7000000 + SEED))" \
  --crosscheck --out "$AUDIT/reference.csv.gz" > "$AUDIT/reference.json"
python3 - "$TRIAL/episodes.csv.gz" "$AUDIT/reference.csv.gz" <<'PY'
import gzip, pathlib, sys
a, b = [gzip.decompress(pathlib.Path(p).read_bytes()) for p in sys.argv[1:]]
if a != b or len(a.splitlines()) != 1025:
    raise SystemExit("Episode audit failed")
PY
```

## Research and acceptance

1. The release check, seed-42 replay, 30 new controls, resource readings and separate profiling builds precede research. The four roles investigate one mechanism, implement a scoped change, integrate it and review the evidence. Each pilot includes invalid-data and interruption drills, the four trainer/scorer combinations, new paired controls and an independent clean rebuild.
2. Only after a passed pilot can the engine register the full roster. The 32 agents have independent responsibilities, memories, model calls and histories. The shared decoder services one short context at a time. It resets context between decisions. The completion budget is 1,200,000 tokens, with at most 512 per decision. Reviewer identities cannot author changes. Duplicate or invalid submissions earn no credit.
3. The initial allocation is eight CPU, six Metal, five PPO, four sample efficiency, three startup, four review and two integration agents. Four protected explorers retain their roles. Hourly reassessment considers measured stage cost and verified gains. Rejected and inconclusive evidence stays searchable. Compatible parent suggestions, controlled mutation, ranked turns and fresh comparison of reduced variants support integration.
4. Executable changes use bounded recipe edits, approved loop annotations, typed MinGRU projection schedules and model-written scalar Metal expressions. The expression compiler checks the polynomial and source inputs before generating shader code. This is only a source-level check. Each patch still needs numerical, learning and independent replay tests. An idea beyond the editing tools enters a separate queue. A different coordinator challenges it and defines a test. A recommended design returns to its author for a scoped implementation attempt. Duplicate, rejected and unrealized designs remain in `designs.csv` with their history. A recommendation earns no performance credit and cannot bypass integration or experimental review. Raw model text cannot execute shell commands, edit the evaluator or read seeds.
5. All owned builds, inference and timed trials share a machine lock. A second lock serializes builds. Two idle samples must pass CPU, GPU, swap, thermal and memory checks before timing. External processes remain under the owner's control. If they are busy the launch waits. Each fresh trainer has PSO caching disabled. The original parent clock includes the export, exit, 1,024 stochastic CPU games, output and hash. Every export is independently rescored and its ordered rows and deterministic probes are compared. The additional audit has its own clock.
6. A private, read-only 100-pair order is committed by hash before the fleet clock. Search agents have no file or database tools. The final seed domain is disjoint from all development seeds. Within each ten pairs exactly five controls run first. The planned phases are 0–2 hours for controls, 2–16 for search and 16–20 for integration. Pilot timing covers waits for quiet conditions and full independent audits. The scheduler budgets 220 launches, including ten first and second launches, and adds a build allowance. From ten development launches onward it rechecks up to the latest 40 completed slots. It can move the freeze earlier within the unchanged deadline. An estimated need exceeding 20 hours raises a timing warning. Missing outcomes stay missing. Once the finalist is fixed, the schedule opens, search stops and no selection changes are allowed.
7. Every candidate must reach 700. Only complete pairs count. Exact identity of policy and game bytes qualifies for playing strength. Otherwise the one-sided lower 95% bound on paired mean score change must be nonnegative, with no drop in observed p10 or success rate. Both median latency and its upper one-sided 95% bound must fall strictly below the target. The final bootstrap uses 20,000 resamples of training seeds. Ten independent rebuilds with first and second launches are reported separately.
8. A separate implementation reads the 200 raw launch records, checks each policy and decompressed game stream against its audited counterpart, and resamples integer nanoseconds and raw point sums by training seed. It must agree with the main analysis, including each threshold decision. See `report/independent-statistics.json` for this check and its additional descriptive two-sided intervals.
9. Every credited decision requires a pinned local model, ordered request and response events, matching transcript hashes and a corresponding note in its owner's history. Integration and review must come from independent agents. Each of the 32 must contribute before launch and again during the campaign. Inspect `report/contributions.csv` alongside the full transcripts and event chain.
10. The agent's action, memory entry and task completion commit together. A planned slot can be reserved once. The WAL journal retains every interrupted, invalid or missing launch. Raw evidence is kept outside Git. The final report includes the launch ledger, one row per pair, cold launches, experiment histories, review records, patches, hashes, coverage, uncertainty and downtime. A stale engine blocks certification.

## Checks

```bash
./bench/metalswarm/Launch\ MetalSwarm.command --validate-only
python3 -B -m unittest discover -s tools/metalswarm/tests -v
python3 -m tools.metalswarm done
```

The first command validates arguments and pins without starting the watchdog. The unit tests use disposable directories. They never populate a campaign or a dashboard with simulated work. Only a completed, fully rechecked winning run can print `PASS 32 agents, 24 h, 100 pairs, quality, parity and verified sub-500 ms`. Otherwise `done` exits with an error.
