"""Checks benchmark sessions without trusting the machine that ran them (BENCHMARK_PLAN.md, amendment 2).

    python3 bench/cross-platform/verify.py SESSION [SESSION ...] [--reevaluate N] [--seed S] [--out FILE]
        [--amended-parity SESSION]

A SESSION is a Metal session (runs/metal/<name>) or a CUDA session copied to the Mac (runs/cuda/<name>). The checks:
- sums: every file matches the session's SHA256SUMS; none is missing and none is unlisted.
- times (amendment 11): every file's modification time matches the seal's MTIMES, to a microsecond: a copy can
  change the times and leave the bytes alone. A seal written before the amendment has no MTIMES, which is a note.
  Where a group of runs says in times_lost.json that a copy truncated its checkpoint file times, the whole seconds
  that survived must fit every run's reconstruction (analysis/runs.py).
- plan: the session ran exactly the jobs the committed configuration plans, and each ran the command that
  configuration produces. Launch order is compared with the plan; a difference is a note, because a resumed session
  reruns an interrupted job later.
- provenance (CUDA): PufferLib ran at the pinned commit with every vendored file verified, the parity gate passed in
  exact matched mode, and every run resolved exactly the configuration it was asked for.
- amendment 8 (CUDA, --amended-parity SESSION): for a session whose parity gate failed, SESSION is the separate session
  that ran only the doctor, fetch, build and parity stages, with amendment 8's battery, and the archive stage, which
  hashes its records. Its gate must have passed and its battery must be the committed plan's; it must have run at
  the pinned PufferLib, from committed code whose parity sources are this checkout's, on the same machine
  configuration. The records hold no host identifiers, so that means the same GPU with its driver and limits, CPU
  model, kernel, OS and compilers. If it passes, the failed gate stops counting as a problem; the report's
  provenance keeps it, as the original reading.
- native (amendment 5): each Track C run's native evaluation played its final checkpoint. For a Metal session,
  evaluated here, its reference side must reproduce the final evaluation; for a CUDA session, whose reference side
  ran on the GPU machine's CPU, a difference is reported. Track C runs without one are listed.
- reevaluate (--reevaluate N): N checkpoints per run group, drawn at random with --seed, are evaluated again with
  this machine's evaluator. Every field but wall_s must match for a Metal session, which was evaluated here. For a
  CUDA session the differences are reported, and every kept tuning checkpoint is evaluated again to show whether
  the tuned trial would change.

Writes a JSON report with --out. Exit status: 0 when no check failed, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import ModuleType

XP = Path(__file__).resolve().parent
REPO = XP.parent.parent
sys.path.insert(0, str(XP))

from analysis.runs import TIMES_LOST_FILE, load_session  # noqa: E402
from runner import envinfo, evaluate, jobs, native_eval, search, select_tuned, upstream  # noqa: E402
from runner.sums import check_sums, check_times, seal_notes  # noqa: E402
from runner.session import utc_now  # noqa: E402

TIMING_KEYS = ("wall_s",)  # the only evaluator fields allowed to differ between two evaluations
BINARIES = {"metalpuffer": "./metalpuffer", "pufferlib": "./puffer"}
NATIVE_KINDS = ("defaults", "tuned")  # amendment 5: the Track C arms, whose final checkpoints are played natively
GATE_FAILED = "parity: the gate did not pass, so no CUDA result is comparable"
# Amendment 8's parity-only session: the stages it may not run, the battery expectations that gate, the machine
# records compared whole (envinfo.linux_cuda) and the sources its parity code comes from
TRAINING_STAGES = ("tuning", "select", "confirmatory", "native", "sizes")
GATED = ("exact", "no_discrete", "never_diverge")
MACHINE_PROBES = ("nvidia_smi_csv", "uname", "os_release", "nvcc", "gcc")
PARITY_SOURCES = ("bench/cross-platform/parity", "bench/cross-platform/cuda", "bench/cross-platform/reference",
                  "bench/cross-platform/Makefile")
NAMED_FILES = 5  # how many differing files a problem names
# Amendment 11: a run whose checkpoint file times were lost, and whose surviving whole seconds contradict its log
LOST_TIMES_PROBLEM = ("no offset from launch to its engine clock fits the whole seconds of its checkpoint file times "
                      "(amendment 11)")


def _with_run_placeholder(cmd: list[str], job_id: str) -> list[str]:
    """The command with its run directory, wherever it was, replaced by <run>."""
    pattern = re.compile(rf"[^\s=]*/{re.escape(job_id)}(?=/|$)")
    return [pattern.sub("<run>", arg) for arg in cmd]


def _first_difference(got: list[str], want: list[str]) -> str:
    for i, (g, w) in enumerate(zip(got, want)):
        if g != w:
            return f"argument {i} is {g!r} where the plan has {w!r}"
    return f"it has {len(got)} arguments where the plan has {len(want)}"


def _recorded_runs(group: Path) -> tuple[dict[str, dict], list[str]]:
    recorded, notes = {}, []
    for run_dir in sorted(p for p in group.iterdir() if p.is_dir()):
        if ".interrupted-" in run_dir.name:
            notes.append(f"{run_dir.name}: an interrupted attempt, set aside")
        elif (run_dir / "job.json").exists():
            recorded[run_dir.name] = json.loads((run_dir / "job.json").read_text())
    return recorded, notes


def check_runs(group: Path, planned: list[jobs.Job], tracks: dict, binary: str) -> dict:
    """The runs in a group against the planned jobs: problems fail verification, notes do not."""
    recorded, notes = _recorded_runs(group)
    plan = {j.job_id: j for j in planned}
    problems = [f"{job_id}: planned but not run" for job_id in plan if job_id not in recorded]
    for job_id, info in recorded.items():
        job = plan.get(job_id)
        if job is None:
            problems.append(f"{job_id}: not in the plan")
            continue
        want = json.loads(json.dumps(asdict(job)))
        differing = sorted(k for k in set(want) | set(info["job"]) if want.get(k) != info["job"].get(k))
        if differing:
            problems.append(f"{job_id}: the recorded job differs from the plan in {', '.join(differing)}")
            continue
        got, expected = _with_run_placeholder(info["command"], job_id), jobs.command(tracks, job, binary, Path("<run>"))
        if got != expected:
            problems.append(f"{job_id}: the command differs from the plan's: {_first_difference(got, expected)}")
    launched = sorted((j for j in recorded if j in plan), key=lambda j: recorded[j]["record"]["launch_wall"])
    in_plan = [j.job_id for j in planned if j.job_id in recorded]
    if launched != in_plan:
        k = next(i for i, (a, b) in enumerate(zip(launched, in_plan)) if a != b)
        notes.append(f"launch order differs from the plan from {launched[k]} on")
    return {"problems": problems, "notes": notes}


def _fetch_problems(fetch: dict | None) -> list[str]:
    """PufferLib must have run at the pinned commit with every vendored file verified."""
    if fetch is None:
        return ["fetch: never ran"]
    pin, problems = upstream.pin(), []
    if fetch.get("head") != pin["commit"]:
        problems.append(f"fetch: PufferLib ran at {fetch.get('head')}, not the pinned {pin['commit']}")
    vendored = len(upstream.read_manifest(upstream.MANIFEST)[1])
    if fetch.get("files_verified") != vendored:
        problems.append(f"fetch: {fetch.get('files_verified')} of the {vendored} vendored files were verified")
    return problems


def check_cuda_provenance(session_dir: Path) -> list[str]:
    state = json.loads((session_dir / "session.json").read_text())
    stages = state.get("stages", {})
    problems = _fetch_problems(stages.get("fetch"))
    parity = stages.get("parity")
    if parity is None:
        problems.append("parity: never ran, so no CUDA result is comparable")
    elif not (parity.get("passed") is True and (parity.get("summary") or {}).get("matched_all_exact") is True):
        problems.append(GATE_FAILED)
    for part in ("tuning", "confirmatory"):
        if not (session_dir / part).is_dir():
            continue
        for job_id, info in _recorded_runs(session_dir / part)[0].items():
            mismatches = (info.get("resolved_config") or {}).get("mismatches")
            if mismatches is None:
                problems.append(f"{job_id}: no PufferLib run log, so its configuration is unconfirmed")
            elif mismatches:
                problems.append(f"{job_id}: resolved a different configuration: {mismatches}")
    return problems


def _breakout_battery() -> ModuleType:
    """parity/run_breakout_parity.py, whose plan an amendment 8 session must have run."""
    if str(XP / "parity") not in sys.path:
        sys.path.insert(0, str(XP / "parity"))
    import run_breakout_parity  # noqa: E402  (parity/ is a directory of scripts, not a package)

    return run_breakout_parity


def _cpu_model(machine: dict) -> str | None:
    lines = (machine.get("cpu") or {}).get("stdout", "").splitlines()
    return next((line.split(":", 1)[1].strip() for line in lines if line.startswith("Model name:")), None)


def machine_differences(a: dict, b: dict) -> list[str]:
    """The fields in which two machine records (envinfo.linux_cuda) differ, by name only: the GPU with its driver and
    limits, the kernel, the OS, the compilers, and the CPU model (not all of lscpu, whose clock readings change)."""
    named = [k for k in MACHINE_PROBES if (a.get(k) or {}).get("stdout") != (b.get(k) or {}).get("stdout")]
    return named + (["cpu model"] if _cpu_model(a) != _cpu_model(b) else [])


def _machine_problems(original_stages: dict, amended_stages: dict) -> list[str]:
    original, amended = ((stages.get("doctor") or {}).get("environment")
                         for stages in (original_stages, amended_stages))
    if original is None or amended is None:
        return ["machine: a session has no machine record (its doctor stage)"]
    differ = machine_differences(original, amended)
    return [f"machine: the two sessions' records differ in {', '.join(differ)}"] if differ else []


def _amended_gate_problems(amended_dir: Path, parity: dict | None) -> list[str]:
    """The gate must have passed, with the committed plan's full CUDA battery, every gated run passing."""
    if parity is None:
        return ["parity: never ran (a failed gate is not saved)"]
    summary, problems = parity.get("summary") or {}, []
    if not (parity.get("passed") is True and summary.get("matched_all_exact") is True
            and summary.get("matched_no_discrete") is True):
        problems.append("parity: the amended gate did not pass")
    report_path = amended_dir / parity["report"]
    if not report_path.exists():
        return [*problems, f"parity: its report {parity['report']} is missing"]
    report = json.loads(report_path.read_text())
    runs = report.get("runs", [])
    planned = [(r["name"], r["expect"]) for r in _breakout_battery().plan("cuda", False)]
    ran = [(r["name"], r["expect"]) for r in runs]
    if (report.get("backend"), report.get("quick"), ran) != ("cuda", False, planned):
        problems.append("parity: the battery is not the full CUDA battery the committed plan defines")
    return problems + [f"parity: {r['name']} did not pass ({r['verdict']})" for r in runs
                       if r["expect"] in GATED and r["verdict"] != "pass"]


def _git_problems(git: dict) -> list[str]:
    """The session must have run committed code whose parity sources are this checkout's."""
    if git.get("status_porcelain"):
        return ["git: it ran from a tree with uncommitted changes"]
    commit = git.get("commit") or ""
    done = subprocess.run(["git", "diff", "--name-only", commit, "HEAD", "--", *PARITY_SOURCES], cwd=REPO,
                          capture_output=True, text=True)
    if not commit or done.returncode != 0:
        return [f"git: its commit {commit[:12]} is not in this repository"]
    changed = done.stdout.split()
    if not changed:
        return []
    more = f" and {len(changed) - NAMED_FILES} more" if len(changed) > NAMED_FILES else ""
    return [f"git: the parity code at {commit[:12]} differs from this checkout's in "
            f"{', '.join(changed[:NAMED_FILES])}{more}"]


def check_amended_parity(session_dir: Path, amended_dir: Path) -> list[str]:
    """BENCHMARK_PLAN.md amendment 8: what keeps amended_dir, the separate parity-only session, from making
    session_dir's CUDA results comparable. Empty when nothing does."""
    if not (amended_dir / "session.json").exists():
        return [f"{amended_dir}: no session.json"]
    state = json.loads((amended_dir / "session.json").read_text())
    stages = state.get("stages", {})
    problems = check_sums(amended_dir)
    if state.get("engine") != "pufferlib":
        problems.append("not a CUDA session")
    trained = [s for s in TRAINING_STAGES if s in stages]
    if trained:
        problems.append(f"not a parity-only session: it also ran {', '.join(trained)}")
    original = json.loads((session_dir / "session.json").read_text()).get("stages", {})
    problems += _fetch_problems(stages.get("fetch"))
    problems += _amended_gate_problems(amended_dir, stages.get("parity"))
    problems += _machine_problems(original, stages)
    return problems + _git_problems(state.get("metalpuffer_git") or {})


def _counted_provenance(report: dict) -> list[str]:
    """The provenance problems that count. Under amendment 8 a passing parity-only session replaces the failed gate,
    and one that does not pass adds its own problems; report["provenance"] keeps the original reading either way."""
    amendment = report.get("amendment_8")
    if amendment is None:
        return report["provenance"]
    if amendment["comparable"]:
        return [p for p in report["provenance"] if p != GATE_FAILED]
    return [*report["provenance"], *(f"amendment 8: {p}" for p in amendment["problems"])]


def _native_problems(run_dir: Path, native: dict, engine: str) -> tuple[list[str], bool]:
    """A native evaluation against its run's evaluations: (problems, whether its reference side differs from
    the final evaluation)."""
    evals = json.loads((run_dir / "evals.json").read_text()) if (run_dir / "evals.json").exists() else {}
    problems = []
    final = next((c for c in evals.get("checkpoints", []) if c.get("final")), None)
    if final is not None and final.get("sha256") != native["checkpoint"]["sha256"]:
        problems.append(f"{run_dir.name}: the native evaluation played a checkpoint other than the final checkpoint")
    evaluated, result = (evals.get("final_eval") or {}).get("result", {}), native["report"].get("result")
    if result is None or "score_mean" not in evaluated:
        return problems, False
    differs = any(result["reference"].get(k) != evaluated.get(k) for k in native_eval.REFERENCE_KEYS)
    if differs and engine == "metalpuffer":
        problems.append(f"{run_dir.name}: the native evaluation's reference side does not reproduce the final "
                        f"evaluation")
    return problems, differs


def check_native(group: Path, engine: str) -> dict:
    """Amendment 5's native evaluations of a run group (see the module's docstring)."""
    out: dict = {"played": [], "missing": [], "reference_differs": [], "problems": []}
    for run_dir in sorted(p for p in group.iterdir()
                          if (p / "job.json").exists() and ".interrupted-" not in p.name):
        if json.loads((run_dir / "job.json").read_text())["job"].get("kind") not in NATIVE_KINDS:
            continue
        if not (run_dir / "native.json").exists():
            out["missing"].append(run_dir.name)
            continue
        out["played"].append(run_dir.name)
        problems, differs = _native_problems(run_dir, json.loads((run_dir / "native.json").read_text()), engine)
        out["problems"] += problems
        if differs:
            out["reference_differs"].append(run_dir.name)
    return out


def check_lost_times(group: Path, tracks: dict) -> dict:
    """Amendment 11, for a group of runs that says a copy truncated its checkpoint file times (TIMES_LOST_FILE): how
    many runs have checkpoints, and which of them no offset from launch to the engine clock fits, given the whole
    second each checkpoint's file time kept (analysis/runs.py, times_consistent)."""
    loaded = load_session(group, budget_for=lambda batch: jobs.budget_steps(tracks, batch))
    timed = [run for run in loaded.runs if run.checkpoints]
    return {"runs": len(timed), "inconsistent": [run.job_id for run in timed if not run.times_consistent]}


def _evaluate_here(run_dir: Path, job: dict, rec: dict, protocol: dict, evaluator: Path) -> dict:
    """One checkpoint evaluated on this machine. A MetalPuffer checkpoint is converted first, and the conversion
    removed afterwards, so the session's files are left as they were."""
    ck = evaluate.Checkpoint(run_dir / rec["file"], rec["steps"], rec["mtime"], rec["final"])
    mpw = Path(f"{ck.path}.mpw")
    made = job["engine"] == "metalpuffer" and not mpw.exists()
    try:
        if made:
            evaluate._convert(ck, evaluate.METALPUFFER)
        return evaluate.evaluate_one(evaluator, job["engine"], ck, job.get("policy", {}), protocol)
    finally:
        if made and mpw.exists():
            mpw.unlink()


def reevaluate(group: Path, n: int, seed: int, evaluator: Path = evaluate.EVALUATOR) -> list[dict]:
    """n evaluated checkpoints that still exist, drawn at random with seed, evaluated again and compared."""
    candidates = []
    for run_dir in sorted(p for p in group.iterdir() if p.is_dir() and (p / "evals.json").exists()):
        job = json.loads((run_dir / "job.json").read_text())["job"]
        evals = json.loads((run_dir / "evals.json").read_text())
        candidates += [(run_dir, job, rec, evals["protocol"]["curve"]) for rec in evals["checkpoints"]
                       if "curve" in rec and (run_dir / rec["file"]).exists()]
    out = []
    for run_dir, job, rec, protocol in random.Random(seed).sample(candidates, min(n, len(candidates))):
        now, then = _evaluate_here(run_dir, job, rec, protocol, evaluator), rec["curve"]
        differs = sorted(k for k in (set(now) | set(then)) - set(TIMING_KEYS) if now.get(k) != then.get(k))
        out.append({"run": run_dir.name, "file": rec["file"], "same": not differs, "differs": differs,
                    "recorded": then, "here": now})
    return out


def check_selection(session_dir: Path, evaluator: Path = evaluate.EVALUATOR) -> dict:
    """Amendment 2: each PufferLib trial's kept checkpoints (its first crossing and its final one) evaluated again
    here, and the trials ranked again by select_tuned's objective. A recorded crossing that does not hold here counts
    as no crossing, because the checkpoints after it were pruned."""
    chosen_there = json.loads((session_dir / "tuned_pufferlib.json").read_text())["trial"]
    trials = []
    for run_dir in sorted(p for p in (session_dir / "tuning").iterdir() if (p / "evals.json").exists()):
        info = json.loads((run_dir / "job.json").read_text())
        if not select_tuned.within_limits(info["job"]["policy"]):  # amendment 10: never a candidate on CUDA
            continue
        evals = json.loads((run_dir / "evals.json").read_text())
        threshold, protocol = evals["tuning_threshold"], evals["protocol"]["curve"]
        crossing = evaluate.first_crossing(evals, threshold)
        final = next((c for c in reversed(evals["checkpoints"]) if c["final"]), None)
        here = {name: _evaluate_here(run_dir, info["job"], rec, protocol, evaluator)
                for name, rec in (("crossing", crossing), ("final", final))
                if rec is not None and (run_dir / rec["file"]).exists()}
        holds = evaluate._reaches(here["crossing"], threshold) if "crossing" in here else None
        trials.append({"trial": info["job"]["seed"], "crossing_holds_here": holds,
                       "time_to_threshold_s": crossing["mtime"] - info["record"]["launch_wall"] if holds else None,
                       "final_score": evaluate.score(here["final"]) if "final" in here else None,
                       "here": here})
    chosen_here = min(trials, key=select_tuned.rank_key)["trial"] if trials else None
    return {"chosen_there": chosen_there, "chosen_here": chosen_here, "changed": chosen_here != chosen_there,
            "trials": trials}


def _config(session_dir: Path, name: str) -> dict:
    path = session_dir / name
    return json.loads((path if path.exists() else XP / "configs" / name).read_text())


CUDA_GROUPS = ("tuning", "confirmatory", "sizes")  # run_cuda.py's stages that train, each in its own directory


def _planned(session_dir: Path, engine: str, phase: str, tracks: dict) -> list[jobs.Job]:
    if phase in ("tuning", "trial"):
        return jobs.tuning_jobs(tracks, search.load_space(), engine)
    if phase == "sizes":
        return jobs.sizes_jobs(tracks, engine)
    return jobs.confirmatory_jobs(tracks, engine, _config(session_dir, f"tuned_{engine}.json"))


def session_groups(session_dir: Path, engine: str, state: dict) -> dict[str, tuple[Path, str]]:
    """Each group of runs to check, as (directory, phase): a Metal session is one phase; a CUDA session keeps each
    training stage in its own directory."""
    if engine == "metalpuffer":
        return {session_dir.name: (session_dir, state["phase"])}
    return {part: (session_dir / part, part) for part in CUDA_GROUPS if (session_dir / part).is_dir()}


def verify_session(session_dir: Path, n: int = 0, seed: int = 0, amended: Path | None = None) -> dict:
    state = json.loads((session_dir / "session.json").read_text())
    engine = state.get("engine", "metalpuffer")
    tracks = _config(session_dir, "tracks.json")
    report: dict = {"engine": engine, "sums": check_sums(session_dir), "sums_notes": seal_notes(session_dir),
                    "times": check_times(session_dir), "groups": {}, "lost_times": {}, "provenance": []}
    for name, (group, phase) in session_groups(session_dir, engine, state).items():
        result = check_runs(group, _planned(session_dir, engine, phase, tracks), tracks, BINARIES[engine])
        if phase == "confirmatory":
            result["native"] = check_native(group, engine)
        if n:
            result["reevaluated"] = reevaluate(group, n, seed)
        report["groups"][name] = result
        if (group / TIMES_LOST_FILE).exists():
            report["lost_times"][name] = check_lost_times(group, tracks)
    if engine == "pufferlib":
        report["provenance"] = check_cuda_provenance(session_dir)
        if amended is not None:
            found = check_amended_parity(session_dir, amended)
            report["amendment_8"] = {"session": str(amended), "problems": found, "comparable": not found}
        if n and (session_dir / "tuning").is_dir() and (session_dir / "tuned_pufferlib.json").exists():
            report["selection"] = check_selection(session_dir)
    problems = [*report["sums"], *report["times"], *_counted_provenance(report),
                *(p for g in report["groups"].values() for p in g["problems"]),
                *(p for g in report["groups"].values() for p in g.get("native", {}).get("problems", [])),
                *(f"{job_id}: {LOST_TIMES_PROBLEM}" for lost in report["lost_times"].values()
                  for job_id in lost["inconsistent"])]
    if engine == "metalpuffer":  # evaluated on this machine, so a re-evaluation must match exactly
        problems += [f"{r['run']}/{r['file']}: evaluates differently here ({', '.join(r['differs'])})"
                     for g in report["groups"].values() for r in g.get("reevaluated", []) if not r["same"]]
    report["problems"] = problems
    return report


def report_notes(result: dict) -> list[str]:
    """What the reader of a session's result should know besides its problems: the seal's notes, then each group's."""
    return [*result.get("sums_notes", []), *(n for g in result["groups"].values() for n in g["notes"])]


def lost_times_lines(result: dict) -> list[str]:
    """One line for each group of runs whose lost checkpoint file times were checked (amendment 11)."""
    return [f"lost times ({name}): the whole seconds of the checkpoint file times fit the reconstruction in "
            f"{lost['runs'] - len(lost['inconsistent'])} of {lost['runs']} runs (amendment 11)"
            for name, lost in result["lost_times"].items()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sessions", nargs="+", type=Path)
    parser.add_argument("--reevaluate", type=int, default=0, metavar="N")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--amended-parity", type=Path, metavar="SESSION",
                        help="amendment 8: the parity-only session that ran the amended CUDA battery")
    args = parser.parse_args()
    report = {"verified_utc": utc_now(), "git": envinfo.git_state(REPO),
              "evaluator_sha256": envinfo.sha256_file(evaluate.EVALUATOR) if evaluate.EVALUATOR.exists() else None,
              "sessions": {}}
    for session_dir in args.sessions:
        result = verify_session(session_dir, args.reevaluate, args.seed, args.amended_parity)
        report["sessions"][str(session_dir)] = result
        notes = report_notes(result)
        count = len(result["problems"])
        print(f"{session_dir}: {'ok' if not count else f'{count} problems'}")
        for line in [*result["problems"], *(f"note: {n}" for n in notes), *lost_times_lines(result)]:
            print(f"  {line}")
        if "amendment_8" in result:
            a = result["amendment_8"]
            if a["comparable"] and GATE_FAILED in result["provenance"]:
                print(f"  original reading: {GATE_FAILED}")
            print(f"  amendment 8 ({a['session']}): " + ("the unfused gate passed on the same machine configuration, "
                  "so the results are comparable under it" if a["comparable"] else "not comparable under it either"))
        if "selection" in result:
            s = result["selection"]
            print(f"  selection: trial {s['chosen_there']} on the GPU machine, trial {s['chosen_here']} here"
                  f"{' (changed)' if s['changed'] else ''}")
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")
    return 1 if any(r["problems"] for r in report["sessions"].values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
