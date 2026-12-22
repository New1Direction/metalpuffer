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
    results = records / "archived-timing" / "result.json"
    if results.is_file():
        data = read(results)
        summary["scorer"] = {
            k: data.get(k) for k in ("eligible", "kind", "complete", "issue", "summary", "estimates_ms")
        }
    next_probe = records / "archived-probes"
    if (next_probe / "scorers.json").is_file():
        from .score_audit import verify_scores

        evidence, pairs = verify_scores(
            read(records / "baseline-01/reference.json"),
            records / "baseline-01/packed",
            records / "published",
            results.parent,
        )
        require(evidence == read(next_probe / "scorers.json"), "score-only receipt drift")
        summary["scorer"] = evidence | dict(pairs=pairs)
        if (next_probe / "result.json").is_file():
            stages = read(next_probe / "result.json")
            summary["scorer"]["profiles_complete"] = stages["complete"]
            summary["scorer"]["profile_count"] = len(stages["profiles"])
            if stages["complete"]:
                summary["scorer"]["estimates_ms"] = stages["estimates_ms"]
    complete = records / "complete-published"
    if (complete / "analysis.json").exists():
        from .published_pairs import verify_all

        all_arms, _ = verify_all(records / "replication30", complete)
        require(all_arms == read(complete / "analysis.json"), "full release check drift")
        summary["all_arms"] = all_arms
    extra = records / "additional-exports"
    if (extra / "analysis.json").is_file():
        from .legacy_replay import verify_legacy

        verified, export_rows = verify_legacy(records / "replication30", extra)
        require(verified == read(extra / "analysis.json"), "prior archived exports differ")
        points = [
            {k: row[k] for k in ("seed", "rollouts", "score", "decisions", "phase")}
            for row in export_rows
            if row["original_arm"] != "b"
        ]
        require(len(points) == verified["policies"] == len({x["seed"] for x in points}), "duplicate points")
        from .queue_load import characterize

        widths, _ = characterize(extra, export_rows)
        summary["additional"] = verified | dict(points=points, occupancy=widths)
    cohort = records / "all-archive-scoring"
    replicated = records / "replication30"
    if (cohort / "verified.json").is_file():
        from .score_audit import verify_scores

        full_verdict, pairs = verify_scores(
            read(replicated / "build/reference.json"),
            replicated / "packed",
            replicated / "published",
            cohort,
        )
        require(full_verdict == read(cohort / "verified.json"), "full CPU controls drift")
        from .score_audit import operating_conditions

        summary["conditions"] = operating_conditions(cohort, pairs)
        previous = summary.get("scorer", {})
        summary["small_comparison"] = previous
        summary["scorer"] = (
            full_verdict
            | dict(pairs=pairs)
            | {
                k: previous[k]
                for k in ("profiles_complete", "profile_count", "estimates_ms")
                if k in previous
            }
        )
    if (records / "attribution/analysis.json").is_file():
        data = read(records / "attribution/analysis.json")
        summary["attribution"] = {
            k: data[k] for k in ("timed", "seeds", "eligible", "statistics", "resources")
        }
    if (replicated / "comparison.json").is_file():
        data = read(replicated / "comparison.json")
        summary["replication"] = {k: v for k, v in data.items() if k != "semantic_checks"}
    assessment = records / "role-assessment"
    if (assessment / "review.json").is_file():
        summary["role_checks"] = read(assessment / "review.json")
        summary["role_checks"]["calls"] = read(assessment / "result.json")["calls"]
    if (lab / "role-interview/review.json").exists():
        from .assessment import interview_review

        summary["interview"] = interview_review(lab / "role-interview")
        require(summary["interview"] == read(lab / "role-interview/review.json"), "interview drift")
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
    reasons.append("The pilot and campaign have not started.")
    cold = records / "cold-archive-checked" / "archived-first-second.json"
    if cold.is_file():
        summary["cold_archive"] = read(cold)
    full = records / "replay30-audit" / "conclusion.json"
    if full.exists():
        summary["replay"] = read(full)
    else:
        example = read(records / "cpu42" / "verdict.json")
        summary["replay"] = dict(
            completed=1,
            seed=42,
            decisions=example["audit"]["decisions_checked"],
            games=1024,
            raw=example["runs"]["packed"]["score"],
        )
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
        }
        for name, item in keys.items():
            if item and j.get("diagnostic:" + name) != item:
                with j.tx():
                    j.set("diagnostic:" + name, item)
                    j.event("diagnostics", name, item)
        j.checkpoint()
        return report(j)
