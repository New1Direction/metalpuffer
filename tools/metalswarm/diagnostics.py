"""Attach only labeled diagnostic evidence. No trial, agent or pilot credit is granted."""

from __future__ import annotations

import csv
import statistics
from pathlib import Path

from .common import EXACT, PIN, REPO, git, read, require, sha
from .monitor import sample
from .report import report
from .store import Journal


def inspect_lab(lab):
    lab = Path(lab).resolve()
    records = lab / "records"
    evidence = lab / "exact-cpu" / "bench/verification/evidence"
    host = read(lab / "prerequisites" / "host-before.json")
    published = read(records / "published/historical.json")
    release = read(records / "baseline-01/outcomes.json")
    faults = read(records / "faults-01/verdict.json")
    require(published["release"] == PIN and published["kind"] == "archive audit only", "bad archive")
    require(git(lab / "exact-cpu", "rev-parse", "HEAD") == EXACT, "different challenger")
    with (evidence / "launches.csv").open() as file:
        runs = [r for r in csv.DictReader(file) if r["phase"] == "confirm"]
    weak = [int(r["seed"]) for r in runs if float(r["raw_score"]) < 700]
    cpu = dict(
        title="Earlier CPU challenger",
        revision=EXACT,
        policies=len(runs),
        below_700=weak,
        median_ms=statistics.median(float(r["launch_to_score_s"]) * 1000 for r in runs),
        evaluation_ms=statistics.median(float(r["verification_s"]) * 1000 for r in runs),
        table_sha=sha(evidence / "launches.csv"),
    )
    access = read(lab / "prerequisites" / "access.json")
    summary = dict(archive=published, challenger=cpu, faults=faults, release=release, access=access)
    from .release_audit import historical

    summary["historical_gates"] = historical()
    monitor = records / "monitor-drill" / "verdict.json"
    if monitor.is_file():
        faults["monitor"] = read(monitor)
    builds = records / "native-validation" / "build-summary.json"
    if builds.exists():
        data = read(builds)
        summary["builds"] = {
            k: data[k] for k in ("revision", "sha_match", "profile", "fit_math", "admiral_metal")
        }
    profile = records / "tables" / "historical-metrics.json"
    if profile.is_file():
        summary["workload"] = read(profile)
    # The first two CPU timing jobs and the initial ablation use a withdrawn
    # physics build. Their raw records stay in the lab and never fill a chart.
    cpu["title"] = "Earlier CPU challenger (disqualified)"
    cpu["eligible"] = False
    original = records / "additional-exports"
    if (original / "progress.json").is_file():
        summary["withdrawal"] = read(original / "progress.json") | dict(
            eligible=False,
            reason="Ordered games changed after a collision. All timings from the old scorer were withdrawn.",
        )
    next_probe = records / "archived-probes"
    if (next_probe / "result.json").exists():
        stages = read(next_probe / "result.json")
        if stages["complete"]:
            summary["queue_profiles"] = dict(
                estimates_ms=stages["estimates_ms"],
                profile_count=len(stages["profiles"]),
                profiles_complete=True,
            )
    complete = records / "complete-published"
    if (complete / "analysis.json").exists():
        from .published_pairs import verify_all

        all_arms, _ = verify_all(records / "replication30", complete)
        require(all_arms == read(complete / "analysis.json"), "full release check drift")
        summary["all_arms"] = all_arms
    extra = records / "repair"
    if (extra / "analysis.json").is_file():
        from .repair import verify_repair

        correction, rows, verified, widths, _, rejection = verify_repair(records, extra)
        points = [
            {k: row[k] for k in ("seed", "rollouts", "score", "decisions", "phase")}
            for row in rows[:330]
            if row["original_arm"] != "b"
        ]
        require(len(points) == verified["policies"] == len({x["seed"] for x in points}), "duplicate points")
        summary["additional"] = verified | dict(points=points, occupancy=widths)
        summary["repair"] = correction
        summary["withdrawal"] = rejection
    cohort = records / "repaired-timing"
    replicated = records / "repaired-study"
    if (cohort / "verified.json").is_file():
        from .quarantine import admissible
        from .score_audit import operating_conditions, verify_scores

        admissible(replicated / "packed/release", replicated / "packed/check")
        full_verdict, pairs = verify_scores(
            read(replicated / "build/reference.json"),
            replicated / "packed",
            replicated / "published",
            cohort,
        )
        require(
            full_verdict == read(cohort / "verified.json")
            and summary["repair"]["release"] == sha(replicated / "packed/release")
            and summary["repair"]["probe"] == sha(replicated / "packed/check"),
            "corrected CPU timing identity changed",
        )
        summary["conditions"] = operating_conditions(cohort, pairs)
        summary["scorer"] = (
            full_verdict | dict(pairs=pairs, physics="frozen object") | summary.get("queue_profiles", {})
        )
    if (records / "repaired-attribution/analysis.json").is_file():
        from .attribution import audit_block

        data, table = audit_block(
            read(replicated / "build/reference.json"),
            replicated / "published",
            records / "repaired-attribution",
        )
        require(data == read(records / "repaired-attribution/analysis.json"), "updated CPU ablation drift")
        summary["attribution"] = dict(rows=table) | {
            k: data[k] for k in ("timed", "seeds", "eligible", "statistics", "resources")
        }
    from .contrast import JOINT, WIDTH, study_name

    for series in (WIDTH, JOINT):
        target = records / ("repaired-" + series)
        if (target / "analysis.json").is_file():
            from .attribution import audit_block, check_report

            plan = read(target / "plan.json")
            data, table = audit_block(
                read(replicated / "build/reference.json"), replicated / "published", target
            )
            require(
                study_name(plan) == series and check_report(target, data) and len(table) == 8,
                "diagnostic CPU comparison changed",
            )
            summary.setdefault("comparison", {})[series] = data | dict(design=plan["design"], rows=table)
    if (records / "assignment/analysis.json").is_file():
        from .assignment import audit as audit_assignment

        summary["assignment"], _ = audit_assignment(
            replicated, records / "repaired-width", records / "assignment"
        )
        require(
            summary["assignment"] == read(records / "assignment/analysis.json"), "assignment record changed"
        )
    tables = REPO / "bench/metalswarm"
    if (tables / "cpu-clocks.json").exists() and len(summary.get("comparison", {})) == 2:
        from .cpu_referee import reconstruct
        from .readiness import replay_windows
        from .receipts import check_handoff

        oracle, launches = reconstruct(records, tables)
        windows, _ = replay_windows(records, launches)
        require(windows == read(tables / "availability.json"), "recorded machine conditions changed")
        summary["windows"] = windows
        require(oracle == read(tables / "cpu-clocks.json"), "archival clock reconstruction changed")
        summary["clocks"] = {key: v for key, v in oracle.items() if key != "statistics"}
        summary["handoff_files"] = check_handoff(lab)
    assessment = records / "role-assessment"
    if (assessment / "review.json").is_file():
        summary["role_checks"] = read(assessment / "review.json")
        summary["role_checks"]["calls"] = read(assessment / "result.json")["calls"]
    if (lab / "role-interview/review.json").exists():
        from .assessment import interview_review

        summary["interview"] = interview_review(lab / "role-interview")
        require(summary["interview"] == read(lab / "role-interview/review.json"), "interview drift")
    if (records / "worksheet/analysis.json").is_file():
        from .local.worksheet import audit as audit_worksheet

        summary["worksheet"] = audit_worksheet(lab, records / "worksheet")
        require(
            summary["worksheet"] == read(records / "worksheet/analysis.json"), "diagnostic worksheet drift"
        )
    if (records / "fusion/analysis.json").is_file():
        from .fusion_check import verify as verify_fusion

        summary["fusion"], _ = verify_fusion(records, records / "fusion")
        require(summary["fusion"] == read(records / "fusion/analysis.json"), "schedule tests changed")
    model = records / "model-rehearsal"
    if (model / "journal.sqlite3").is_file():
        with Journal(model, readonly=True) as rehearsal:
            require(not rehearsal.get("start"), "no live results in the historical replay lab")
            rows = rehearsal.rows(
                "SELECT id,task,state,input_tokens,output_tokens,elapsed,error FROM inference ORDER BY id"
            )
            summary["rehearsal"] = dict(
                calls=len(rows),
                records=rows,
                campaign_credit=0,
                kind="Local decoder trials on archival information only",
            )
    reasons = []
    if (
        not release[0]["passed"]
        and "no Metal device" in (records / "baseline-01/command-1.log").read_text()
    ):
        reasons.append("The clean parity gate could not access a Metal device.")
    if (
        not release[1]["passed"]
        and "No Metal device" in (records / "baseline-01/replay/process.log").read_text()
    ):
        reasons.append("The fresh seed-42 trainer stopped for the same reason.")
    if not access["loopback"]["ready"]:
        reasons.append("Localhost binding was denied.")
    if summary.get("worksheet", {}).get("guards_passed") == 0:
        reasons.append("The local CPU model failed all four evidence tasks.")
    reasons.append("The pilot and campaign have not started.")
    cold = records / "cold-archive-checked" / "archived-first-second.json"
    if cold.is_file():
        summary["cold_archive"] = read(cold)
    if "repair" in summary:
        check = summary["repair"]
        summary["replay"] = dict(
            completed=check["distinct_policies"],
            decisions=check["unique_decisions"],
            games=check["unique_games"],
            replays=check["repaired_replays"],
            engine=check["implementation"],
            eligible=False,
        )
    else:
        summary["replay"] = dict(completed=0, games=0, decisions=0, eligible=False)
    for variant in ("probe", "ssd-probe"):
        src = lab / "prerequisites" / "met4l-03" / (variant + ".json")
        if src.exists():
            probe = read(src)
            summary.setdefault("probes", {})[variant] = probe
            summary["model"] = dict(
                name="DeepSeek-V2-Lite · CPU", time_s=probe["time_s"], matches=probe["matches"]
            )
    cached = lab / "prerequisites/met4l-04/probe.json"
    if cached.is_file():
        result = read(cached)
        summary.setdefault("probes", {})["bounded"] = result
        summary["model"] = dict(
            name="DeepSeek-V2-Lite · CPU",
            time_s=result["time_s"],
            rate=result["decode_per_s"],
            matches=result["matches"],
        )
    root = lab / "inspection"
    with Journal(root, create=True) as j:
        require(not j.get("start") and not j.one("SELECT id FROM launches"), "wrong diagnostics root")
        j.set("phase", "preflight")
        j.set("hardware", host["hardware"])
        j.set("engine", git(REPO, "rev-parse", "HEAD"))
        j.set("diagnostics", summary)
        j.set("blocker", " ".join(reasons))
        j.observe(sample(lab, pressure=False))
        keys = {
            "archive_integrity": published["aggregate"],
            "historical_parity": summary["historical_gates"],
            "historical_release_table": summary.get("all_arms"),
            "historical_challenger": cpu,
            "fault_drill": faults,
            "gpu_reproduction": release,
            "scorer_replay": summary["replay"],
            "withdrawn_scorer": summary.get("withdrawal"),
            "replacement_audit": summary.get("repair"),
            "model_probe": summary.get("model"),
            "diagnostic_model_calls": summary.get("rehearsal"),
            "build_reproduction": summary.get("builds"),
            "historical_scorer_comparison": summary.get("scorer"),
            "archival_cpu_attribution": summary.get("attribution"),
            "independent_cpu_replication": summary.get("replication"),
            "diagnostic_role_checks": summary.get("role_checks"),
            "additional_replays": {k: v for k, v in summary.get("additional", {}).items() if k != "points"},
            "diagnostic_conditions": summary.get("conditions"),
            "diagnostic_interview": summary.get("interview"),
            "diagnostic_worksheet": summary.get("worksheet"),
            "generated_scorers": summary.get("fusion"),
            "additional_cpu_studies": summary.get("comparison"),
            "queue_assignments": summary.get("assignment"),
            "independent_clocks": summary.get("clocks"),
            "cpu_availability": summary.get("windows"),
        }
        for name, item in keys.items():
            if item and j.get("diagnostic:" + name) != item:
                with j.tx():
                    j.set("diagnostic:" + name, item)
                    j.event("diagnostics", name, item)
        j.checkpoint()
        return report(j)
