"""Runs the CUDA side of the benchmark on a Linux machine with one NVIDIA GPU (BENCHMARK_PLAN.md).

One command on the GPU machine, from the repository root:
    bash bench/cross-platform/run_cuda.sh

The stages run in this order:
  doctor        checks the machine, and every tool and library PufferLib's build needs (runner/doctor.py);
                with --install-deps it first installs the Debian or Ubuntu packages it can
  fetch         clones PufferLib, checks out the pinned commit and checks every vendored file against it
  build         builds PufferLib with its own build.sh, unmodified (./build.sh breakout --cu), and builds the evaluator
  parity        builds and runs the CUDA parity battery; the session stops if it fails, the plan's gate (section 3).
                Then the Admiral battery (PufferLib's admiral.cu against its CPU reference), whose result is
                recorded and reported but gates nothing: the benchmark does not train Admiral
  tuning        Track B: 24 trials, each evaluated on this machine's CPU and pruned (plan amendment 2)
  select        picks the tuned configuration by the plan's objective
  confirmatory  Track A, defaults and tuned arms, 30 runs each in one shuffled order, then the sustained block
  native        plan amendment 5: plays each defaults and tuned run's final checkpoint in breakout.cu on this GPU
                (runner/native_eval.py, with the parity harness the parity stage built)
  sizes         exploratory (plan amendment 4): Track A at hidden sizes 32 to 256, three seeds each
  archive       SHA256SUMS over the session, a tarball of its records, and the commands to copy it to the Mac

session.json records each stage as it finishes. --resume skips the stages that finished, and inside tuning and
confirmatory it skips every run that finished. During every run, nvidia-smi samples the board every 100 ms and the
GPU's processes every second (runner/gpusampler.py).

--dry-run needs no GPU. It prints every command the session would run, and checks every PufferLib override against
the vendored ini files.

The runner never rents, buys or provisions anything, and it changes nothing in PufferLib.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
XP = HERE.parent
REPO = XP.parent.parent
sys.path.insert(0, str(XP))

from runner import (doctor, envinfo, gpusampler, jobs, native_eval, procs, search, select_tuned,  # noqa: E402
                    upstream)
from runner.session import (GAP_S, MAX_SWAP_GROWTH, MIN_FREE_DISK, finish_trial, needs_training,  # noqa: E402
                            record_resume, set_aside, summarize, utc_now, write_sums)

RUNS = XP / "runs" / "cuda"
CHECKOUT = RUNS / "pufferlib"
VENDORED_CONFIG = XP / "reference" / "pufferlib" / "config"
BINARY = "./puffer"  # relative to the checkout, PufferLib's working directory: it reads config/ from there
ENGINE = "pufferlib"
STAGES = ("doctor", "fetch", "build", "parity", "tuning", "select", "confirmatory", "native", "sizes", "archive")
CONFIGS = ("tracks.json", "search_space.json")  # copied into each session, which reads only its copies
NATIVE_HARNESS = XP / "build" / "breakout_parity_cuda_fma"  # amendment 5's tool, built by the parity stage
NATIVE_KINDS = ("defaults", "tuned")  # the Track C arms; Track A keeps no checkpoints


def run_pufferlib_job(job: jobs.Job, tracks: dict, session_dir: Path, checkout: Path, gpu_fields: list[str],
                      nvidia_smi: str = "nvidia-smi") -> dict:
    """One PufferLib run: overrides checked first, the GPU sampled throughout, the resolved configuration checked
    after. A run that resolved anything other than what it was asked stops the session."""
    run_dir = (session_dir / job.job_id).resolve()  # PufferLib runs in its checkout, so every path is absolute
    cmd = jobs.command(tracks, job, BINARY, run_dir)
    jobs.check_pufferlib_overrides(cmd, checkout / "config")
    if run_dir.exists():
        set_aside(run_dir)
    run_dir.mkdir(parents=True)
    guard = procs.memory_guard(MAX_SWAP_GROWTH, MIN_FREE_DISK, session_dir)
    with gpusampler.GpuSampler(run_dir / "gpu.csv", gpu_fields, nvidia_smi=nvidia_smi,
                               apps_csv=run_dir / "gpu_apps.csv"):
        record = procs.run(cmd, checkout, run_dir / "stdout.log", job.wall_limit_s, guard=guard)
    log = run_dir / "logs" / "breakout" / f"{job.job_id}.ini"
    mismatches = upstream.resolved_mismatches(cmd, log.read_text()) if log.exists() else None
    out = {"job": asdict(job), "command": cmd, "record": asdict(record),
           "resolved_config": {"log": str(log.relative_to(run_dir)) if log.exists() else None,
                               "mismatches": mismatches}}
    (run_dir / "job.json").write_text(json.dumps(out, indent=1))
    if mismatches:
        raise SystemExit(f"{job.job_id} resolved a different configuration than it was asked to run: {mismatches}")
    return out


def parity_commands(session_dir: Path) -> dict[str, list[list[str]]]:
    """The parity stage's builds and batteries, each battery's output directory last. Breakout's are the gate;
    Admiral's are reported only. <utc> stands for the stage's start time."""
    return {
        "gate": [["bash", str(XP / "cuda" / "build_parity.sh"), str(CHECKOUT), str(XP / "build")],
                 [sys.executable, str(XP / "parity" / "run_breakout_parity.py"), "--backend", "cuda", "--no-build",
                  "--out", str(session_dir / "parity" / "<utc>")]],
        "reported": [["bash", str(XP / "cuda" / "build_admiral_parity.sh"), str(CHECKOUT), str(XP / "build")],
                     [sys.executable, str(XP / "parity" / "run_admiral_parity.py"), "--backend", "cuda",
                      "--no-build", "--out", str(session_dir / "parity-admiral" / "<utc>")]],
    }


def admiral_dry_run() -> list[str]:
    """Every run of the Admiral battery, with its declared expectation (parity/run_admiral_parity.py)."""
    sys.path.insert(0, str(XP / "parity"))
    import run_admiral_parity  # noqa: E402  (parity/ is a directory of scripts, not a package)

    return run_admiral_parity.dry_run("cuda", False, XP / "build", None)


def dry_run(tracks: dict, space: dict, tuned: dict | None) -> list[str]:
    lines = [f"stages: {', '.join(STAGES)}"]
    commands = parity_commands(Path("<session>"))
    lines += [f"parity gate: {' '.join(cmd)}" for cmd in commands["gate"]]
    lines += [f"parity reported, not a gate: {' '.join(cmd)}" for cmd in commands["reported"]]
    lines += [f"parity reported, not a gate: admiral run {line}" for line in admiral_dry_run()]
    for job in jobs.tuning_jobs(tracks, space, ENGINE):
        cmd = jobs.command(tracks, job, BINARY, Path("<run>"))
        jobs.check_pufferlib_overrides(cmd, VENDORED_CONFIG)
        lines.append(f"tuning {job.job_id} {' '.join(cmd)}")
    if tuned is None:
        lines.append("confirmatory: the tuned arm (30 runs) joins the order once the select stage has chosen it")
    for job in jobs.confirmatory_jobs(tracks, ENGINE, tuned, include_tuned=tuned is not None):
        cmd = jobs.command(tracks, job, BINARY, Path("<run>"))
        jobs.check_pufferlib_overrides(cmd, VENDORED_CONFIG)
        lines.append(f"confirmatory {job.job_id} {' '.join(cmd)}")
    lines.append(f"native {NATIVE_HARNESS.relative_to(REPO)} --mode native: the final checkpoint of each "
                 f"confirmatory {' and '.join(NATIVE_KINDS)} run, under the final-score protocol")
    for job in jobs.sizes_jobs(tracks, ENGINE):
        cmd = jobs.command(tracks, job, BINARY, Path("<run>"))
        jobs.check_pufferlib_overrides(cmd, VENDORED_CONFIG)
        lines.append(f"sizes {job.job_id} {' '.join(cmd)}")
    return lines


# Stages. Each takes the session directory, the arguments and the session record, and returns what it records.

def _require(state: dict, stage: str) -> dict:
    if stage not in state["stages"]:
        raise SystemExit(f"run the {stage} stage first")
    return state["stages"][stage]


def _apt_install(packages: list[str]) -> None:
    sudo = [] if os.geteuid() == 0 else ["sudo"]
    subprocess.run([*sudo, "apt-get", "update"], check=True)
    subprocess.run([*sudo, "apt-get", "install", "-y", "--no-install-recommends", *packages], check=True)


def stage_doctor(session_dir: Path, args: argparse.Namespace, state: dict) -> dict:
    machine = doctor.this_machine()
    report = doctor.examine(machine, session_dir / "doctor", args.allow_other_gpu)
    packages = doctor.missing_packages(report)
    if not report.ok and args.install_deps and packages:
        _apt_install(packages)
        report = doctor.examine(machine, session_dir / "doctor", args.allow_other_gpu)
    for c in report.checks:
        print(f"{'ok  ' if c.ok else 'FAIL'} {c.name:16s} {c.detail}" + (f"\n     fix: {c.fix}" if not c.ok else ""))
    result = {"checks": [asdict(c) for c in report.checks], "library_path": report.library_path}
    (session_dir / "doctor" / "doctor.json").write_text(json.dumps(result, indent=1))
    if not report.ok:
        raise SystemExit("the machine is not ready: fix the failed checks above, then rerun with --resume")
    return {**result, "gpu_fields": gpusampler.supported_fields(), "environment": envinfo.linux_cuda()}


def stage_fetch(session_dir: Path, args: argparse.Namespace, state: dict) -> dict:
    return upstream.fetch(CHECKOUT, session_dir / "fetch.log")


def _build_env(state: dict, args: argparse.Namespace) -> dict[str, str]:
    env = {"NVCC_ARCH": args.nvcc_arch}
    aliases = _require(state, "doctor")["library_path"]
    if aliases:
        env["LIBRARY_PATH"] = os.pathsep.join([*aliases, *filter(None, [os.environ.get("LIBRARY_PATH")])])
    return env


def stage_build(session_dir: Path, args: argparse.Namespace, state: dict) -> dict:
    _require(state, "fetch")
    built = upstream.build(CHECKOUT, session_dir / "build.log", _build_env(state, args))
    with (session_dir / "build.log").open("a") as log:
        subprocess.run(["make", "-C", str(XP), "eval"], check=True, stdout=log, stderr=subprocess.STDOUT)
    evaluator = XP / "build" / "breakout_eval"
    return {**built, "evaluator_sha256": envinfo.sha256_file(evaluator)}


def _concrete(cmd: list[str], utc: str) -> list[str]:
    return [part.replace("<utc>", utc) for part in cmd]


def stage_parity(session_dir: Path, args: argparse.Namespace, state: dict) -> dict:
    _require(state, "build")
    env = {**os.environ, **_build_env(state, args)}
    utc = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    build, battery = (_concrete(cmd, utc) for cmd in parity_commands(session_dir)["gate"])
    out = Path(battery[-1])
    out.parent.mkdir(parents=True, exist_ok=True)
    with (session_dir / "parity-build.log").open("a") as log:
        subprocess.run(build, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
    done = subprocess.run(battery, env=env)
    report_path = out / "parity_report.json"
    summary = json.loads(report_path.read_text())["summary"] if report_path.exists() else None
    passed = done.returncode == 0 and summary is not None and summary.get("matched_all_exact") is True
    if not passed and not args.continue_without_parity:
        raise SystemExit(f"the CUDA parity gate failed (exit {done.returncode}): every CUDA result would be "
                         f"reported as not comparable. Report: {report_path}. The session stops here.")
    admiral = admiral_parity(session_dir, env, utc)
    print(f"Admiral parity (reported, not a gate): {admiral['status']}", flush=True)
    return {"passed": passed, "report": str(report_path.relative_to(session_dir)), "summary": summary,
            "admiral": admiral}


def admiral_parity(session_dir: Path, env: dict[str, str], utc: str) -> dict:
    """Builds and runs the Admiral battery. Never raises: whatever happens is recorded and the session goes on,
    because the benchmark does not train Admiral (compatibility.md). Its report says how the port and PufferLib's
    CUDA env compare with the reference."""
    build, battery = (_concrete(cmd, utc) for cmd in parity_commands(session_dir)["reported"])
    out = Path(battery[-1])
    log_name = "parity-admiral.log"
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with (session_dir / log_name).open("a") as log:
            built = subprocess.run(build, env=env, stdout=log, stderr=subprocess.STDOUT)
            if built.returncode != 0:
                return {"status": "build_failed", "exit": built.returncode, "log": log_name}
            done = subprocess.run(battery, env=env, stdout=log, stderr=subprocess.STDOUT)
    except OSError as err:
        return {"status": "error", "error": str(err), "log": log_name}
    report_path = out / "parity_report.json"
    try:
        summary = json.loads(report_path.read_text())["summary"]
    except (OSError, ValueError, KeyError):
        return {"status": "no_report", "exit": done.returncode, "log": log_name}
    passed = done.returncode == 0 and summary.get("matched_all_exact") is True
    return {"status": "passed" if passed else "failed", "exit": done.returncode, "log": log_name,
            "report": str(report_path.relative_to(session_dir)),
            "summary": {k: summary.get(k) for k in ("matched_all_exact", "failed", "curriculum_moved_in", "env_only")}}


def _preflight_runs(state: dict) -> list[str]:
    built = _require(state, "build")
    if envinfo.sha256_file(CHECKOUT / "puffer") != built["sha256"]:
        raise SystemExit("./puffer changed since the build stage: rebuild in a new session")
    _require(state, "parity")
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                          capture_output=True, text=True, check=True).stdout.strip()
    if apps:
        raise SystemExit(f"another process is using the GPU: {apps}")
    return _require(state, "doctor")["gpu_fields"]


def _run_all(job_list: list[jobs.Job], tracks: dict, out_dir: Path, fields: list[str],
             after: Callable[[Path], object] | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, job in enumerate(job_list):
        run_dir = out_dir / job.job_id
        if needs_training(run_dir):
            if i and job.kind != "sustained":
                time.sleep(GAP_S)
            out = run_pufferlib_job(job, tracks, out_dir, CHECKOUT, fields)
            print(f"[{i + 1:3d}/{len(job_list)}] {summarize(job, out)}", flush=True)
        if after is not None:
            after(run_dir)


def stage_tuning(session_dir: Path, args: argparse.Namespace, state: dict) -> dict:
    fields = _preflight_runs(state)
    tracks, space = _configs(session_dir)
    trials = jobs.tuning_jobs(tracks, space, ENGINE)
    _run_all(trials, tracks, session_dir / "tuning", fields,
             after=lambda run_dir: finish_trial(run_dir, tracks, args.workers))
    return {"trials": [j.job_id for j in trials]}


def stage_select(session_dir: Path, args: argparse.Namespace, state: dict) -> dict:
    _require(state, "tuning")
    chosen = select_tuned.select(session_dir / "tuning", ENGINE, *_configs(session_dir))
    text = json.dumps(chosen, indent=1) + "\n"
    (session_dir / "tuned_pufferlib.json").write_text(text)
    (XP / "configs" / "tuned_pufferlib.json").write_text(text)
    return {"trial": chosen["trial"], "args": chosen["args"]}


def stage_confirmatory(session_dir: Path, args: argparse.Namespace, state: dict) -> dict:
    fields = _preflight_runs(state)
    _require(state, "select")
    tracks, _ = _configs(session_dir)
    tuned = json.loads((session_dir / "tuned_pufferlib.json").read_text())
    job_list = jobs.confirmatory_jobs(tracks, ENGINE, tuned)
    _run_all(job_list, tracks, session_dir / "confirmatory", fields)
    return {"order": [j.job_id for j in job_list]}


def play_native(confirmatory: Path, tracks: dict, harness: Path, workers: int) -> dict:
    """Plays the final checkpoint of each Track C run that has no native.json yet, so that a resumed stage
    picks up where it stopped."""
    todo = [run_dir for run_dir in sorted(p for p in confirmatory.iterdir() if (p / "job.json").exists())
            if json.loads((run_dir / "job.json").read_text())["job"]["kind"] in NATIVE_KINDS
            and not (run_dir / "native.json").exists()]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        outs = list(pool.map(lambda d: native_eval.native_run(d, tracks, harness=harness, host_engine=ENGINE),
                             todo))
    for run_dir, out in zip(todo, outs):
        print(native_eval.summary_line(run_dir, out), flush=True)
    return {"harness_sha256": envinfo.sha256_file(harness), "played": [d.name for d in todo]}


def stage_native(session_dir: Path, args: argparse.Namespace, state: dict) -> dict:
    _preflight_runs(state)
    _require(state, "confirmatory")
    tracks, _ = _configs(session_dir)
    return play_native(session_dir / "confirmatory", tracks, NATIVE_HARNESS, args.workers)


def stage_sizes(session_dir: Path, args: argparse.Namespace, state: dict) -> dict:
    fields = _preflight_runs(state)
    _require(state, "confirmatory")
    tracks, _ = _configs(session_dir)
    job_list = jobs.sizes_jobs(tracks, ENGINE)
    _run_all(job_list, tracks, session_dir / "sizes", fields)
    return {"order": [j.job_id for j in job_list]}


def stage_archive(session_dir: Path, args: argparse.Namespace, state: dict) -> dict:
    write_sums(session_dir)
    records = session_dir.parent / f"{session_dir.name}-records.tar.gz"

    def keep(info: tarfile.TarInfo) -> tarfile.TarInfo | None:  # confirmatory checkpoints travel separately
        parts = Path(info.name).parts
        return None if len(parts) > 3 and parts[1] == "confirmatory" and parts[3] == "checkpoints" else info

    with tarfile.open(records, "w:gz") as tar:
        tar.add(session_dir, arcname=session_dir.name, filter=keep)
    print("Copy to the Mac (bench/cross-platform/runs/cuda/), then run verify.py there:\n"
          f"  scp <gpu-host>:{records} .\n"
          f"  rsync -a --partial <gpu-host>:{session_dir}/ {session_dir.name}/   # checkpoints, about "
          f"{sum(p.stat().st_size for p in session_dir.rglob('*.bin')) / (1 << 30):.1f} GiB")
    return {"records": records.name, "sha256": envinfo.sha256_file(records)}


STAGE_FUNCTIONS = {"doctor": stage_doctor, "fetch": stage_fetch, "build": stage_build, "parity": stage_parity,
                   "tuning": stage_tuning, "select": stage_select, "confirmatory": stage_confirmatory,
                   "native": stage_native, "sizes": stage_sizes, "archive": stage_archive}


def start_session(session_dir: Path, argv: list[str]) -> None:
    """A new session: its record, and copies of the configuration every stage reads from here on."""
    session_dir.mkdir(parents=True, exist_ok=True)
    for name in CONFIGS:
        shutil.copy2(XP / "configs" / name, session_dir / name)
    (session_dir / "session.json").write_text(json.dumps(
        {"engine": ENGINE, "started_utc": utc_now(), "pin": upstream.pin(), "metalpuffer_git": envinfo.git_state(REPO),
         "configs": {name: envinfo.sha256_file(session_dir / name) for name in CONFIGS}, "argv": argv, "stages": {}},
        indent=1))


def _configs(session_dir: Path) -> tuple[dict, dict]:
    return jobs.load_tracks(session_dir / "tracks.json"), search.load_space(session_dir / "search_space.json")


def _save_stage(session_dir: Path, stage: str, result: dict) -> dict:
    path = session_dir / "session.json"
    state = json.loads(path.read_text())
    state = {**state, "stages": {**state["stages"], stage: {"finished_utc": utc_now(), **result}}}
    path.write_text(json.dumps(state, indent=1))
    return state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", help="session name (default: cuda-<UTC time>); reuse it with --resume")
    parser.add_argument("--resume", action="store_true", help="continue a session: skip finished stages and runs")
    parser.add_argument("--stages", default=",".join(STAGES), help="comma-separated subset, in the fixed order")
    parser.add_argument("--dry-run", action="store_true", help="print every planned command; needs no GPU")
    parser.add_argument("--install-deps", action="store_true", help="apt-get install what the doctor finds missing")
    parser.add_argument("--allow-other-gpu", action="store_true", help="run on a GPU other than an RTX 5090")
    parser.add_argument("--continue-without-parity", action="store_true",
                        help="go on after a failed parity gate; every result is then labelled not comparable")
    parser.add_argument("--nvcc-arch", default=os.environ.get("NVCC_ARCH", "native"))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if args.dry_run:
        tuned_path = XP / "configs" / "tuned_pufferlib.json"
        tuned = json.loads(tuned_path.read_text()) if tuned_path.exists() else None
        print("\n".join(dry_run(jobs.load_tracks(), search.load_space(), tuned)))
        return 0
    if sys.platform != "linux":
        raise SystemExit("run_cuda.py runs on Linux with an NVIDIA GPU (use --dry-run elsewhere)")
    wanted = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = sorted(set(wanted) - set(STAGES))
    if unknown:
        raise SystemExit(f"unknown stages {unknown}; the stages are {', '.join(STAGES)}")
    session_dir = RUNS / (args.session or f"cuda-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
    if (session_dir / "session.json").exists() and not args.resume:
        raise SystemExit(f"{session_dir} exists: pass --resume to continue it")
    if not (session_dir / "session.json").exists():
        start_session(session_dir, sys.argv[1:])
    else:
        record_resume(session_dir, {"git": envinfo.git_state(REPO), "argv": sys.argv[1:]})
    state = json.loads((session_dir / "session.json").read_text())
    for stage in (s for s in STAGES if s in wanted):
        if stage in state["stages"]:
            print(f"{stage}: finished earlier, skipped")
            continue
        print(f"== {stage}", flush=True)
        state = _save_stage(session_dir, stage, STAGE_FUNCTIONS[stage](session_dir, args, state))
    print(f"session {session_dir.name}: {', '.join(state['stages'])} finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
