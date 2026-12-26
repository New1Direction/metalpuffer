"""python3 -m tools.metalswarm --help"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import supervisor
from .archive import audit
from .bench import check_evidence, make_spec
from .common import (
    DEFAULT,
    HERE,
    MACHINE,
    PIN,
    SCHEDULE,
    Blocked,
    Invalid,
    lock,
    read,
    require,
    sha,
)
from .faults import drill
from .models import files_for
from .monitor import hardware, metal_device, sample
from .report import done, report, snapshot, truth
from .store import Journal
from .trials import building, group, one, retire
from .workspace import source_check, verify_manifest


def parser():
    p = argparse.ArgumentParser(description="MetalSwarm · on-device Breakout research")
    p.add_argument("--root", type=Path, default=DEFAULT, help="private laboratory directory")
    sub = p.add_subparsers(dest="command", required=True)

    def command(name, help):
        item = sub.add_parser(name, help=help)
        item.add_argument("--root", type=Path, default=argparse.SUPPRESS)
        return item

    s = command("start", "start or reconnect the detached local watchdog")
    s.add_argument("--agents", type=int, choices=[32], default=32)
    s.add_argument("--hours", type=int, choices=[24], default=24)
    s.add_argument("--backend", choices=("auto", "apple", "met4l", "gguf"), default="auto")
    s.add_argument("--model", type=Path, help="local GGUF or met4L weight directory")
    s.add_argument(
        "--stage-experts",
        action="store_true",
        help="temporarily stage external met4L experts with a 7 GiB reserve",
    )
    s.add_argument("--met4l", type=Path, help="met4L checkout with source")
    s.add_argument("--tokenizer", type=Path)
    s.add_argument("--tokenizer-python", type=Path)
    s.add_argument("--port", type=int, default=8765)
    s.add_argument(
        "--validate-only", action="store_true", help="validate command and code pins without launching"
    )
    command("doctor", "check local prerequisites")
    quiet = command(
        "quiet-check", "test current machine availability without starting work or reserving a slot"
    )
    quiet.add_argument(
        "--wait", type=int, default=0, help="maximum retry window in seconds, from 0 to 3600"
    )
    command("pause", "pause at a safe boundary")
    command("resume", "resume without resetting the deadline")
    command("stop", "close the campaign permanently after the current trial")
    command("report", "export evidence, CSV files, summary, patches and dashboard")
    command("done", "independently recheck all acceptance criteria")
    command("status", "show live state").add_argument("--json", action="store_true")
    r = command("replay", "separate clean development replay for one experiment")
    r.add_argument("--experiment", type=int, required=True)
    r.add_argument("--seed", type=int, help="one of that experiment's original development seeds")
    command("audit-gates", "recheck the historical parity and numerical test records offline")
    h = command("audit-cold", "reconcile the historical first and second launch evidence")
    h.add_argument("out", type=Path)
    old = command("audit-prior", "recompute the 130 previous CPU development comparisons")
    old.add_argument("out", type=Path)
    a = command("audit-archive", "verify the local historical study objects")
    a.add_argument("out", type=Path)
    c = command("cpu-study", "rebuild the frozen judge and verify all 30 historical exports on CPU")
    c.add_argument("out", type=Path)
    c.add_argument("--resume-pending", action="store_true")
    checkpt = command("pause-diagnostic", "pause an archival replay at the next safe boundary")
    checkpt.add_argument("out", type=Path)
    checkpt.add_argument("--clear", action="store_true", help="clear request, without starting any work")
    pr_all = command(
        "replay-published",
        "add the 30 longer controls and ten consecutive policies to a completed CPU study",
    )
    pr_all.add_argument("study", type=Path)
    pr_all.add_argument("out", type=Path)
    pr_all.add_argument("--timeout", type=int, default=7200)
    phases = pr_all.add_mutually_exclusive_group()
    for opt in ("--prepare-only", "--resume-pending", "--audit-only"):
        phases.add_argument(opt, action="store_true")
    ar = command(
        "replay-exports", "independently check all 330 archived launch exports in the earlier local study"
    )
    ar.add_argument("study", type=Path, help="completed cpu-study with frozen reference")
    ar.add_argument("out", type=Path)
    ar.add_argument("--archive", type=Path, help="path to the local 20261221.zip")
    ar.add_argument("--timeout", type=int, default=21600)
    ar.add_argument(
        "--workload", type=Path, help="new output directory for archived batch widths, with --audit-only"
    )
    mode = ar.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--resume-pending", action="store_true")
    mode.add_argument("--audit-only", action="store_true")
    fuse = command("check-fusion", "build and verify three generated CPU kernels on stored exports")
    fuse.add_argument("records", type=Path)
    fuse.add_argument("out", type=Path)
    fuse.add_argument("--timeout", default=7200, type=int)
    steps = fuse.add_mutually_exclusive_group()
    for opt in ("--prepare-only", "--resume-pending", "--audit-only"):
        steps.add_argument(opt, action="store_true")
    witness = command(
        "explain-collision", "recompute both stored collision differences from code and binary evidence"
    )
    witness.add_argument("records", type=Path)
    repair = command(
        "recheck-physics", "verify the withdrawn CPU study and separately audit its replacement"
    )
    repair.add_argument("records", type=Path, help="local diagnostic records including the failed study")
    repair.add_argument("out", type=Path)
    repair.add_argument("--timeout", type=int, default=28800)
    steps = repair.add_mutually_exclusive_group()
    for opt in ("--prepare-only", "--resume-pending", "--audit-only"):
        steps.add_argument(opt, action="store_true")
    sc = command("score-archive", "measure two CPU scorers only, without training or campaign credit")
    sc.add_argument("study", type=Path, help="completed cpu-study directory")
    sc.add_argument("out", type=Path)
    sc.add_argument("--count", type=int, default=6)
    sc.add_argument(
        "--resume-pending",
        action="store_true",
        help="continue an explicitly paused or idle-blocked --scorers-only plan",
    )
    sc.add_argument("--timeout", type=int, default=900)
    sc.add_argument("--scorers-only", action="store_true", help="skip extra instrumented profiles")
    au = command(
        "audit-scores", "verify score-only pairs against the plan, raw results and CPU crosschecks"
    )
    au.add_argument("study", type=Path)
    au.add_argument("paired", type=Path)
    au.add_argument(
        "--conditions", action="store_true", help="include workload and quiet-gate distributions"
    )
    pr = command("finish-profiles", "after an idle timeout, finish only the pending CPU stage probes")
    pr.add_argument("study", type=Path)
    pr.add_argument("paired", type=Path)
    pr.add_argument("out", type=Path)
    pr.add_argument("--timeout", type=int, default=1800)
    at = command(
        "cpu-attribution",
        "characterize CPU encoder, projection and batch width on archived policies",
    )
    at.add_argument("study", type=Path)
    at.add_argument("out", type=Path)
    at.add_argument("--count", type=int, default=8)
    from .contrast import STUDIES

    at.add_argument(
        "--series", choices=STUDIES, help="preregistered comparison, defaults to mechanisms for new studies"
    )
    at.add_argument("--timeout", type=int, default=7200)
    mode = at.add_mutually_exclusive_group()
    mode.add_argument("--audit-only", action="store_true")
    mode.add_argument(
        "--resume-pending", action="store_true", help="after idle timeout, run only the unstarted arms"
    )
    load = command("trace-assignments", "reconstruct worker scheduling on the untimed width probes")
    load.add_argument("study", type=Path)
    load.add_argument("paired", type=Path, help="completed --series width study")
    load.add_argument("out", type=Path)
    load.add_argument("--timeout", type=int, default=3600)
    mode = load.add_mutually_exclusive_group()
    mode.add_argument("--resume-pending", action="store_true")
    mode.add_argument("--audit-only", action="store_true")
    mc = command(
        "assess-model", "challenge a local decoder with four archival prompts without starting a campaign"
    )
    mc.add_argument("out", type=Path, help="new directory for the compiled runtime and journal")
    mc.add_argument(
        "--lab", type=Path, default=Path.home() / "MetalSwarm-lab", help="read-only archival evidence"
    )
    mc.add_argument("--backend", choices=("apple", "met4l", "gguf"), required=True)
    mc.add_argument(
        "--interview", action="store_true", help="diagnostic met4L question-by-question generation"
    )
    mc.add_argument(
        "--stage-experts",
        action="store_true",
        help="temporarily stage met4L model experts with 10 GiB free reserve",
    )
    for flag in ("--model", "--met4l", "--tokenizer", "--tokenizer-python"):
        mc.add_argument(flag, type=Path)
    clocks = command(
        "audit-cpu-clocks", "independently recompute all corrected CPU timings from raw records"
    )
    clocks.add_argument("records", type=Path)
    vm = command("verify-lab", "verify the local archive evidence and frozen CPU reference")
    vm.add_argument("lab", type=Path, nargs="?", default=Path.home() / "MetalSwarm-lab")
    t = command("drill", "isolate and test invalid data and process interruption")
    t.add_argument("source", type=Path)
    t.add_argument("out", type=Path)
    if len(sys.argv) > 1 and sys.argv[1] in ("_worker", "_watch", "_keeper"):
        command(sys.argv[1], argparse.SUPPRESS)
    return p


def settings(a):
    result = {k: getattr(a, k) for k in ("backend", "agents", "hours", "port")}
    require(1024 <= a.port <= 65535, "choose a non-privileged port")
    for key in ("model", "met4l", "tokenizer", "tokenizer_python"):
        val = getattr(a, key)
        if val is not None:
            result[key] = str(val.expanduser().absolute())
    if a.backend == "gguf" or (a.backend == "auto" and a.model is not None):
        files_for("gguf", a.model)
    if a.stage_experts:
        require(a.backend == "met4l", "staging requires --backend met4l")
        result["stage_experts"] = True
    if a.backend == "met4l":
        files_for("met4l", a.model, a.tokenizer, a.tokenizer_python)
    return result


def fresh_replay(root, eid, seed):
    with Journal(root, readonly=True) as j:
        ref = read(j.get("reference"))
        verify_manifest(ref, full=True)
        probe = Path(j.get("original_probe"))
        exp = one(j, eid)
        require(exp["revision"] and exp["kind"] != "control-only", "no development candidate")
        known = j.results(f"x{eid}-cross")
        candidates = {r["seed"]: r for r in known if r["arm"] == "CC" and r["state"] == "verified"}
        require(candidates, "nothing eligible to reproduce")
        if seed is None:
            seed = next(iter(candidates))
        require(seed in candidates and seed < SCHEDULE["final_seed_range"][0], "unknown development seed")
        revision = j.get("engine")
        original = candidates[seed]
    require(metal_device(), "Metal unavailable")
    folder = root / "replays" / f"x{eid}-{time.time_ns()}"
    with Journal(folder, create=True) as clone:
        from .workspace import pin_engine

        clone.set("engine", revision)
        pin_engine(clone)
        (folder / "trees").mkdir()
        replica = building(clone, exp, ref, "replica", search=False)
        try:
            spec = make_spec(seed, "candidate", ref, probe, replica, trainer=True, scorer=True)
            (row,) = group(clone, "independent-replay", [spec], ref, replica)
            require(
                check_evidence(row) and all(row[k] == original[k] for k in ("policy", "games", "score")),
                "independent replay does not reproduce the outcome",
            )
            clone.checkpoint()
            return {
                "reproduced": True,
                "revision": row["revision"],
                "seed": seed,
                "score": row["score"],
                "wall_ms": row["wall_ms"],
                "evidence": str(folder),
            }
        finally:
            retire(clone, replica)


def print_status(j, as_json):
    d = snapshot(j) if as_json else truth(j)
    if as_json:
        print(json.dumps(d, sort_keys=True, allow_nan=False))
        return
    print(f"MetalSwarm {d['state']} · {d['phase']}")
    print(f"{d['agents']['credited']}/32 credited agents | {d['coverage']['elapsed'] / 3600:.3f}/24 hours")
    if d["reason"]:
        print(d["reason"])
    if d["url"]:
        print("Dashboard", d["url"])
    elif (j.root / "dashboard.html").exists():
        print("Saved view", (j.root / "dashboard.html").as_uri())
    print("Evidence", j.root)


def dispatch(a):
    command = a.command
    root = a.root.expanduser().resolve()
    if command == "start":
        config = settings(a)
        if a.validate_only:
            from .roles import PROTECTED, ROLES

            require(len(ROLES) == 32 and len(PROTECTED) >= 4, "role allocation")
            print(
                json.dumps(
                    dict(
                        command=config,
                        revision=source_check(),
                        reference=PIN,
                        contract=sha(HERE / "contract.json"),
                        launched=False,
                        root=str(root),
                    ),
                    indent=2,
                )
            )
        else:
            print(json.dumps(supervisor.launch(root, config), indent=2))
        return 0
    if command == "_watch":
        return supervisor.watch(root)
    if command == "_keeper":
        return supervisor.keeper(root)
    if command == "_worker":
        return supervisor.worker_entry(root)
    if command == "audit-gates":
        from .release_audit import historical

        print(json.dumps(historical(), indent=2, sort_keys=True))
        return 0
    if command == "audit-cold":
        from .cold_archive import historical_cold

        print(json.dumps(historical_cold(a.out), indent=2))
        return 0
    if command == "audit-prior":
        from .common import seal
        from .prior import earlier_cpu
        from .report import export_table

        info, rows = earlier_cpu()
        folder = a.out.expanduser().resolve()
        folder.mkdir(mode=0o700, parents=True, exist_ok=False)
        seal(folder / "prior-study.json", info)
        export_table(folder / "prior-trials.csv", rows)
        print(json.dumps(info, indent=2))
        return 0
    if command == "audit-archive":
        print(json.dumps(audit(a.out), indent=2))
        return 0
    if command == "pause-diagnostic":
        from .diagnostic_pause import request

        print(json.dumps(request(a.out, clear=a.clear), indent=2))
        return 0
    if command == "cpu-study":
        from .cpu_study import run_corpus

        print(json.dumps(run_corpus(a.out, resume=a.resume_pending), indent=2))
        return 0
    if command in ("audit-scores", "finish-profiles"):
        from .score_audit import finish_profiles, verify_scores

        study = a.study.expanduser().resolve()
        args = (
            read(study / "build/reference.json"),
            study / "packed",
            study / "published",
            a.paired.expanduser().resolve(),
        )
        if command == "audit-scores":
            response, pairs = verify_scores(*args)
            if a.conditions:
                from .score_audit import operating_conditions

                response["conditions"] = operating_conditions(args[-1], pairs)
        else:
            response = finish_profiles(*args, a.out.expanduser(), timeout=a.timeout)
        print(json.dumps(response, indent=2))
        return 0
    if command == "replay-published":
        from .published_pairs import replay_all, verify_all

        if a.audit_only:
            result, _ = verify_all(a.study, a.out)
            require(result == read(a.out.expanduser() / "analysis.json"), "full release analysis changed")
        else:
            result = replay_all(
                a.study, a.out, resume=a.resume_pending, prepare=a.prepare_only, timeout=a.timeout
            )
        print(json.dumps(result, indent=2))
        return 0
    if command == "check-fusion":
        from .fusion_check import run

        print(
            json.dumps(
                run(
                    a.records,
                    a.out,
                    prepare_only=a.prepare_only,
                    resume=a.resume_pending,
                    audit=a.audit_only,
                    timeout=a.timeout,
                ),
                indent=2,
            )
        )
        return 0
    if command == "explain-collision":
        from .rounding import explain

        print(json.dumps(explain(a.records), indent=2))
        return 0
    if command == "recheck-physics":
        from .repair import repair, verify_repair

        if a.audit_only:
            result = verify_repair(a.records, a.out)[0]
        else:
            result = repair(
                a.records, a.out, prepare=a.prepare_only, resume=a.resume_pending, timeout=a.timeout
            )
        print(json.dumps(result, indent=2))
        return 0
    if command == "replay-exports":
        from .legacy_replay import DEFAULT_SOURCE, replay_exports, verify_legacy

        require(
            a.timeout > 0 and (not a.archive or not (a.resume_pending or a.audit_only)),
            "unexpected archive or timeout",
        )
        require(a.audit_only or not a.workload, "workload analysis requires --audit-only")
        if a.audit_only:
            result, checked = verify_legacy(a.study, a.out)
            require(read(a.out.expanduser() / "analysis.json") == result, "legacy replay analysis drift")
            if a.workload:
                from .common import seal
                from .queue_load import characterize
                from .report import export_table

                workload, rows = characterize(a.out.expanduser(), checked)
                dest = a.workload.expanduser().resolve()
                dest.mkdir(mode=0o700, parents=True, exist_ok=False)
                seal(dest / "archive-workload.json", workload)
                export_table(dest / "archive-workload.csv", rows)
                result["workload"] = workload
        else:
            result = replay_exports(
                a.study,
                a.out,
                source=a.archive or DEFAULT_SOURCE,
                resume=a.resume_pending,
                prepare=a.prepare_only,
                timeout=a.timeout,
            )
        print(json.dumps(result, indent=2))
        return 0
    if command == "score-archive":
        from .cpu_study import paired_scores

        study = a.study.expanduser().resolve()
        result = paired_scores(
            read(study / "build/reference.json"),
            study / "packed",
            study / "published",
            a.out,
            count=a.count,
            timeout=a.timeout,
            profile=not a.scorers_only,
            resume=a.resume_pending,
        )
        print(json.dumps(result["summary"], indent=2))
        return 0
    if command == "assess-model":
        from .assessment import run_assessment

        result = run_assessment(a)
        print(json.dumps(result, indent=2))
        return (
            0
            if len(result["calls"]) == 4 and all(c["state"] == "diagnostic" for c in result["calls"])
            else 2
        )
    if command == "audit-cpu-clocks":
        from .cpu_referee import reconstruct

        tables = HERE.parents[1] / "bench/metalswarm"
        verdict, _ = reconstruct(a.records, tables)
        require(verdict == read(tables / "cpu-clocks.json"), "CPU clock referee mismatch")
        print(json.dumps(verdict, indent=2))
        return 0
    if command == "verify-lab":
        from .receipts import verify_lab

        print(json.dumps(verify_lab(a.lab.expanduser()), indent=2))
        return 0
    if command == "cpu-attribution":
        from .attribution import audit_block, characterize, check_report, resume_pending

        study = a.study.expanduser().resolve()
        args = (read(study / "build/reference.json"), study / "published", a.out.expanduser())
        from .contrast import STANDARD, study_name

        if a.audit_only or a.resume_pending:
            existing = study_name(read(a.out.expanduser() / "plan.json"))
            require(a.series is None or existing == a.series, "incorrect study selected")
        if a.audit_only:
            response, _ = audit_block(*args)
            check_report(a.out.expanduser(), response)
        elif a.resume_pending:
            response = resume_pending(*args, timeout=a.timeout)
        else:
            response = characterize(*args, count=a.count, timeout=a.timeout, series=a.series or STANDARD)
        print(json.dumps(response, indent=2))
        return 0
    if command == "trace-assignments":
        from .assignment import trace

        data = trace(
            a.study, a.paired, a.out, audit_only=a.audit_only, resume=a.resume_pending, timeout=a.timeout
        )
        print(json.dumps(data, indent=2))
        return 0
    if command == "drill":
        print(json.dumps(drill(a.source, a.out), indent=2))
        return 0
    if command == "quiet-check":
        from .readiness import check_window

        result = check_window(root, wait=a.wait)
        print(json.dumps(result, indent=2))
        return 0 if result["quiet"] else 2
    if command == "doctor":
        machine = hardware()
        existing = next(folder for folder in (root, *root.parents) if folder.is_dir())
        result = dict(
            host=machine,
            metal=metal_device(),
            sample=sample(existing),
            release=PIN,
            revision=source_check(),
            python=sys.version.split()[0],
        )
        print(json.dumps(result, indent=2))
        return 0 if result["metal"] and machine["chip"] == "Apple M4" else 2
    if command == "replay":
        print(json.dumps(fresh_replay(root, a.experiment, a.seed), indent=2))
        return 0
    with Journal(root, readonly=command in ("status", "done")) as j:
        if command == "status":
            print_status(j, a.json)
        elif command == "report":
            with lock(MACHINE):
                print(report(j))
        elif command == "done":
            print(done(j))
        elif command in ("pause", "resume", "stop"):
            if command == "resume":
                require((root / "settings.json").is_file(), "no launch settings in this evidence directory")
            j.request(command)
            if command == "resume":
                print(json.dumps(supervisor.launch(root, read(root / "settings.json")), indent=2))
            elif command == "stop":
                try:
                    with (
                        lock(root / "keeper.lock"),
                        lock(root / "supervisor.lock"),
                        lock(root / "worker.lock"),
                    ):
                        from .engine import finish

                        finish(j, "operator stop")
                        report(j)
                except Blocked:
                    pass
            print_status(j, False)
    return 0


def main():
    os.umask(0o077)
    try:
        return dispatch(parser().parse_args())
    except (Blocked, Invalid, FileNotFoundError, PermissionError) as exc:
        print(f"MetalSwarm: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
