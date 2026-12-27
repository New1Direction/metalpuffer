# Breakout verifier callers

Build from the repository root with `bash bench/verification/build.sh`.
Use `bash bench/verification/build.sh build/checked --check-bits` for the
diagnostic worker. Relative output paths start in `bench/verification/`.

## Live scoring

- `build.sh` links `worker.c` with the CPU scorer's `frozen.c` and the
  judge's compiled `breakout_ref_fma.o`. The same pair must pass
  `../cpu_breakout/scorer/regression.c`, including seed 941323, game 595.
  `policy.h`, `sparse.h`, `projection.h` and `check.h` handle inference and checks.
- `run.py` selects `build/verify` for training. Its `using` context installs
  `records` in the learning evaluator. `standalone` scores an existing policy.
  `confirm.py` runs that launcher and its checked probe. `trial.py` chooses
  a trial's own `build/verify` or the learning queue.
- `../metalswarm/lab/adapters.py` starts or resumes `../metalswarm/campaign.py`.
  `Mac.tree` builds the verifier. `Campaign.pair` uses the control scorer for
  both arms except when testing a candidate scorer. `Mac.launch` passes the
  path to `../metalswarm/trial.py`, which calls `verification.using` around
  `../learning/run_one.py`. `Mac.audit` separately calls `oracle.reference`.
  The lab's `EVALUATOR.lock` pins both MetalSwarm launchers. Their existing
  interface selects the corrected worker without changing either file.
- `profile/profile_worker.py` and `profile/floor.py` link the same wrapper.
  The math probe alone instruments a separate reference object and checks
  its output against saved judge bytes. These probes and `records` pass
  `--require-frozen` so a stale worker fails before returning a score.

## Other paths

- `oracle.py` uses the single-process judge. `run.py --legacy` uses the
  learning queue. `--crosscheck` uses both. `profile/build_profile.py` and
  `profile/profile_queue.py` instrument the judge and queue. The default GPU
  recipe in `../reproduce/run.py` uses the queue. The CPU recipe and
  `tools/metalswarm/scorers` have their own builds.
- `archive.py`, `audit.py` and `test_verification.py` cover the original
  study. `history/` preserves the three superseded files byte for byte.
  The audit still checks all 11 source hashes. `direct.c` stays at its
  original path for the audit and MetalSwarm ledger quotes. The campaign's
  patch allowlist still names it. No live build compiles it.
- `../reproduce/check_public.py` reads the archived launches and pairs.
  `tools/metalswarm/{diagnostics,legacy_replay,prior,receipts}.py` use
  historical inputs. MetalSwarm's manifest, ledger, lab registry, hypotheses
  and journal refer to archived data or source. Its offline checks validate
  those records. Its campaign tests use a stand-in oracle.
  `../metalswarm/emulate/startup.py` adds this directory to its import
  path to reconstruct a training command without scoring.
- `../VERIFY_UNDER_100MS.md` records the study commands. `../metalswarm/PROTOCOL.md`
  describes the campaign. `../reproduce/{BASELINES,PLAN}.md`, `RELEASE.md` and
  `tools/metalswarm/scorers/README.md` link the study or its audit.
