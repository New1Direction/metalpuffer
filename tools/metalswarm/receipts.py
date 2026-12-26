"""Local evidence manifest and independent verification for this historical diagnostic lab."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from .archive import STUDY
from .common import CONTRACT, EXACT, HERE, PIN, REPO, git, read, require, seal, sha
from .store import Journal
from .workspace import verify_manifest


def list_inputs(lab):
    """Includes failures, job drivers, outcomes and diagnostic artifacts, never credentials or language model weights."""
    lab = Path(lab).resolve()
    receipt = {}
    for name in (
        "records",
        "jobs",
        "prerequisites",
        "role-interview",
        "exact-cpu/bench/verification/evidence",
    ):
        for f in sorted((lab / name).rglob("*")):
            if not f.is_file() or f.is_symlink() or f.name.endswith(("-shm", "-wal", ".lock")):
                continue
            require(f.resolve().is_relative_to(lab), "lab file escapes the lab")
            receipt[str(f.relative_to(lab))] = sha(f)
    return receipt


def check_files(folder, entries):
    folder = Path(folder).resolve()
    for name, fingerprint in entries.items():
        f = folder / name
        require(
            f.resolve() == f and f.is_relative_to(folder) and f.is_file() and sha(f) == fingerprint,
            "missing or changed evidence " + name,
        )
    return len(entries)


def check_handoff(lab):
    """Require the paused, sealed first export to survive continuation byte for byte."""
    folder = Path(lab) / "jobs/repaired_study"
    study = Path(lab) / "records/repaired-study"
    replay = study / "replays"
    pause = read(folder / "pause.json")
    resumed = read(folder / "continuation.json")
    plan = sha(replay / "plan.json")
    progress = read(replay / "progress.json")
    require(
        pause["first"] == 263227
        and pause["attempted"] == 1
        and pause["exit"] == 2
        and pause["plan"] == plan
        and pause["ticket"] == dict(plan=plan, acknowledged=False, state="requested")
        and pause["ack"] == dict(plan=plan, acknowledged=True, state="requested")
        and resumed["release"] == dict(plan=plan, acknowledged=True, state="cleared")
        and resumed["pause"] == sha(folder / "pause.json")
        and resumed["eligible"] is False
        and resumed["unchanged"] is True
        and resumed["untouched_first"] is True
        and resumed["pass_count"] == len(progress["completed"]) == 30
        and not progress["failed"]
        and pause["completed"] == progress["completed"][:1]
        and pause["completed"][0]["seed"] == pause["first"]
        and resumed["table"] == sha(study / "tables/historical-metrics.json")
        and resumed["conclusion"] == sha(replay / "conclusion.json"),
        "CPU pause and continuation disagree",
    )
    require(
        set(pause["prefix"])
        == {str(f.relative_to(study)) for f in (replay / "263227").rglob("*") if f.is_file()}
        and pause["prefix"]["replays/263227/verdict.json"] == pause["completed"][0]["receipt"],
        "incomplete first export",
    )
    return check_files(study, pause["prefix"])


def recheck_studies(lab):
    """Reconstruct all matched CPU, order, ablation and decoder verdicts from local evidence."""
    import csv

    from .archive_metrics import replication_check
    from .assessment import verify_role_history
    from .attribution import audit_block, check_report
    from .score_audit import operating_conditions, verify_scores

    folder = REPO / "bench/metalswarm"
    raw = Path(lab) / "records"
    original = raw / "baseline-01"
    rebuilt = raw / "replication30"

    def match_table(stem, verdict, rows):
        require(
            verdict == read(folder / (stem + ".json")) and not verdict["eligible"],
            "analysis differs " + stem,
        )
        from .report import sheet_value

        with (folder / (stem + ".csv")).open(newline="") as fp:
            reader = csv.DictReader(fp)
            fields = {k for r in rows for k in r}
            require(
                reader.fieldnames
                and len(reader.fieldnames) == len(fields)
                and set(reader.fieldnames) == fields
                and list(reader) == [{k: str(sheet_value(row.get(k))) for k in fields} for row in rows],
                "table differs " + stem,
            )

    from .faults import verify_drill
    from .release_audit import historical

    drills = verify_drill(raw / "published/42", raw / "faults-01", separate_monitor=raw / "monitor-drill")
    gates = historical()
    require(
        gates == read(folder / "historical-gates.json") and not gates["eligible"], "historical parity drift"
    )
    replication = replication_check(raw)
    require(
        replication == read(folder / "replication.json") == read(rebuilt / "comparison.json"),
        "CPU replication changed",
    )
    from .published_pairs import verify_all

    whole, table = verify_all(rebuilt, raw / "complete-published")
    require(whole == read(raw / "complete-published/analysis.json"), "archived schedule differs")
    match_table("published-all", whole, table)
    ref = read(original / "reference.json")
    old, rows = verify_scores(ref, original / "packed", raw / "published", raw / "archived-timing")
    match_table("archived-scorers", old, rows)
    cohort = raw / "all-archive-scoring"
    new, rows = verify_scores(
        read(rebuilt / "build/reference.json"), rebuilt / "packed", rebuilt / "published", cohort
    )
    require(
        read(folder / "full-archive-plan.json") == read(cohort / "plan.json")
        and new == read(cohort / "verified.json")
        and len(rows) == 30,
        "full study changed",
    )
    match_table("full-archive-scorers", new, rows)
    require(
        operating_conditions(cohort, rows) == read(folder / "operating-conditions.json"),
        "resource analysis changed",
    )
    ablations, rows = audit_block(ref, raw / "published", raw / "attribution")
    require(
        read(folder / "archived-attribution-plan.json") == read(raw / "attribution/plan.json"),
        "ablation plan changed",
    )
    match_table("archived-attribution", ablations, rows)
    from .assessment import interview_review
    from .collision import verify_matrix
    from .fusion_check import verify as verify_fusion

    matrix = read(raw / "score-build-matrix/verdict.json")
    require(
        matrix["builds"] == verify_matrix(raw, extended=True) == verify_matrix(raw)
        and matrix["binaries"] == 2 * len(matrix["builds"]) == 16
        and matrix["fixtures"] == 3
        and matrix["unchanged"] is True
        and matrix["eligible"] is False,
        "the third regression fixture changed an executable",
    )
    from .assignment import witness

    require(witness(raw) == read(folder / "dispatch-sanity.json"), "reconstructed schedules differ")
    from .quarantine import RETIRED, admissible
    from .repair import verify_repair
    from .rounding import explain

    require(
        explain(raw) == read(folder / "wall-rounding.json"), "collision arithmetic or object trace changed"
    )

    repair, all_rows, supplemental, occupancy, load_rows, rejection = verify_repair(raw, raw / "repair")
    require(
        rejection == read(folder / "disqualification.json")
        and rejection["binaries"] == RETIRED
        and sha(rebuilt / "packed/release") == RETIRED["release"],
        "missing scorer disqualification",
    )
    pause = read(Path(lab) / "jobs/replacement_frozen_resume122/continuation.json")
    schedule = read(raw / "repair/plan.json")
    require(
        pause["verified"] == 122
        and pause["engine"] == schedule["engine"]
        and pause["plan"] == sha(raw / "repair/plan.json")
        and pause["probe"] == repair["probe"] == schedule["probe"]
        and pause["previous"] == "replacement_frozen_archive"
        and (Path(lab) / "jobs/replacement_frozen_archive/exit.rc").read_text().strip() == "1",
        "operator handoff does not match replay plan",
    )
    match_table("repair", repair, all_rows)
    if (raw / "fusion/analysis.json").exists():
        fusion, compiled = verify_fusion(raw, raw / "fusion")
        require(fusion == read(raw / "fusion/analysis.json"), "kernel checks changed")
        match_table("fusion", fusion, compiled)
    match_table("additional-exports", supplemental, all_rows[:330])
    fixed = raw / "repaired-study"
    measured = raw / "repaired-timing"
    n_fixed = n_ablation = 0
    final_ref = None
    if (fixed / "build/reference.json").is_file():
        final_ref = read(fixed / "build/reference.json")
        verify_manifest(final_ref, full=True)
        admissible(fixed / "packed/release", fixed / "packed/check")
        require(
            sha(fixed / "packed/release") == repair["release"]
            and sha(fixed / "packed/check") == repair["probe"],
            "independent build did not reproduce replacement binaries",
        )
        from .archive_metrics import collect

        summary, old_table, new_table = collect(fixed / "published", fixed / "replays")
        require(
            len(old_table) == len(new_table) == 30
            and all(
                r["scorer_sha256"] == repair["release"] and r["probe_sha256"] == repair["probe"]
                for r in new_table
            )
            and summary == read(fixed / "tables/historical-metrics.json"),
            "incomplete independent build",
        )
    if (measured / "verified.json").is_file():
        require(final_ref is not None, "repaired timing lacks a reference build")
        fixed_report, paired_rows = verify_scores(
            final_ref, fixed / "packed", fixed / "published", measured
        )
        require(
            fixed_report == read(measured / "verified.json")
            and read(measured / "plan.json") == read(folder / "repaired-plan.json")
            and operating_conditions(measured, paired_rows) == read(folder / "repaired-conditions.json"),
            "updated matched comparison differs",
        )
        match_table("repaired-scorers", fixed_report, paired_rows)
        n_fixed = fixed_report["completed_pairs"]
    from .contrast import JOINT, STANDARD, WIDTH, study_name

    updated = raw / "repaired-attribution"
    if (updated / "analysis.json").is_file():
        require(final_ref is not None, "repaired ablation lacks a reference build")
        fixed_block, block_rows = audit_block(final_ref, fixed / "published", updated)
        require(
            study_name(read(updated / "plan.json")) == STANDARD
            and fixed_block == read(updated / "analysis.json")
            and read(updated / "plan.json") == read(folder / "repaired-attribution-plan.json"),
            "updated ablation differs",
        )
        for arm in ("packed", "dense", "generic", "both"):
            arm_dir = updated / "builds" / arm / "scorer"
            admissible(arm_dir / "release", arm_dir / "check")
        match_table("repaired-attribution", fixed_block, block_rows)
        n_ablation = fixed_block["timed"]
    extra_contrasts = {}
    for series in (WIDTH, JOINT):
        stem = "repaired-" + series
        data = raw / stem
        if not (data / "analysis.json").exists():
            continue
        require(final_ref is not None, "missing renewed CPU study")
        plan = read(data / "plan.json")
        block, block_rows = audit_block(final_ref, fixed / "published", data)
        require(
            study_name(plan) == series
            and "design" in plan
            and plan == read(folder / (stem + "-plan.json"))
            and check_report(data, block)
            and block["timed"] == 32
            and len(block_rows) == 8,
            "wrong CPU comparison " + series,
        )
        match_table(stem, block, block_rows)
        extra_contrasts[series] = block["timed"]
    if (raw / "assignment/analysis.json").is_file():
        from .assignment import audit as audit_assignment

        assignment, rows = audit_assignment(fixed, raw / "repaired-width", raw / "assignment")
        require(
            assignment == read(raw / "assignment/analysis.json") and not assignment["timed"],
            "assignment record changed",
        )
        match_table("assignment", assignment, rows)
        extra_contrasts["untimed_assignments"] = assignment["observations"]
    from .cpu_referee import reconstruct

    handoff = check_handoff(lab)
    oracle, launches = reconstruct(raw, folder)
    match_table("cpu-clocks", oracle, launches)
    from .readiness import replay_windows

    windows, window_rows = replay_windows(raw, launches)
    match_table("availability", windows, window_rows)
    match_table("archive-workload", occupancy, load_rows)
    require(
        occupancy["all_policies"]["live_decisions"] == supplemental["unique_decisions"],
        "different live work across studies",
    )
    roles = verify_role_history(raw / "role-assessment")
    diagnostic = interview_review(Path(lab) / "role-interview")
    require(
        diagnostic == read(folder / "interview.json") == read(Path(lab) / "role-interview/review.json"),
        "interview drift",
    )
    from .local.worksheet import audit as audit_worksheet

    worksheet = audit_worksheet(Path(lab), raw / "worksheet")
    require(
        worksheet == read(raw / "worksheet/analysis.json") == read(folder / "worksheet.json")
        and worksheet["campaign_credit"] == 0,
        "diagnostic worksheet drift",
    )
    return dict(
        rejected_fault_cases=len(drills["invalid"]),
        worker_recovery=drills["crash"]["chain"],
        monitor_recovery=drills["monitor"]["chain"],
        preserved_first_export_files=handoff,
        independent_clocks=oracle["clocks"],
        independent_statistics=oracle["comparisons"],
        independent_games=oracle["games"],
        availability_samples=windows["combined"]["samples"],
        worksheet_cases=len(worksheet["calls"]),
        worksheet_passed=worksheet["guards_passed"],
        worksheet_tokens=worksheet["checked_tokens"],
        historical_paths=len(gates["paths"]),
        withdrawn_physics=True,
        withdrawn_rows=rejection["disagreeing_launches"],
        corrected_archived_policies=repair["distinct_policies"],
        corrected_pairs=n_fixed,
        corrected_ablations=n_ablation,
        contrast_launches=extra_contrasts,
        full_release_exports=whole["fully_verified_exports"],
        full_release_decisions=whole["live_decisions"],
        replicated=replication["unchanged"],
        archival_pairs=new["completed_pairs"],
        initial_pairs=old["completed_pairs"],
        ablation_launches=ablations["timed"],
        ordered_games=replication["games"],
        live_decisions=replication["decisions"],
        role_checks=roles,
        interview_prompts=diagnostic["prompts"],
        additional_exports=supplemental["verified_exports"],
        additional_distinct=supplemental["policies"],
        additional_decisions=supplemental["unique_decisions"],
    )


def seal_once(file, data):
    if Path(file).exists():
        require(
            read(file) == data and not Path(file).stat().st_mode & 0o222,
            "immutable receipt already differs",
        )
    else:
        seal(file, data)


def assemble(lab, output):
    """Build one immutable diagnostic index. The tracked subset uses relative names only."""
    lab = Path(lab).resolve()
    raw = lab / "records"
    deps = lab / "prerequisites"
    frozen = read(raw / "baseline-01/reference.json")
    verify_manifest(frozen, full=True)
    current = git(REPO, "rev-parse", "HEAD")
    require(not git(REPO, "status", "--porcelain", "--", "tools/metalswarm"), "commit engine sources first")
    require(
        not git(
            REPO,
            "diff",
            "--name-only",
            PIN,
            "--",
            "src",
            "runtime",
            "examples",
            "bench/learning",
            "bench/head_to_head",
        ),
        "reference drift",
    )
    require(
        all(not p.stat().st_size for d in (raw, lab / "role-interview") for p in d.rglob("*-wal")),
        "checkpoint evidence journals first",
    )
    checks = recheck_studies(lab)
    runtimes = {}
    for name in ("met4l-03", "met4l-04", "apple-02", "gguf-01"):
        rec = read(deps / name / "runtime.json")
        require(sha(deps / name / "inference") == rec["hash"], "runtime drift")
        runtimes["met4l_uncached" if name == "met4l-03" else rec["kind"]] = dict(
            directory="prerequisites/" + name,
            sha256=rec["hash"],
            source_hashes={Path(k).name: v for k, v in rec["inputs"].items()},
        )
    weights = {
        k: {"name": Path(v["file"]).name, "bytes": v["size"], "sha256": v["sha256"]}
        for k, v in read(deps / "weights.json")["files"].items()
    }
    with Journal(raw / "model-rehearsal", readonly=True) as j:
        require(not j.get("start"), "use the campaign report for a real run")
        calls = j.rows(
            "SELECT id,task,state,input_tokens,output_tokens,elapsed,error FROM inference ORDER BY id"
        )
        chain = j.chain()
    models = dict(
        local_only=True,
        concurrency=1,
        model="DeepSeek-V2-Lite Q4",
        adapters=runtimes,
        inputs=weights,
        calls=calls,
        chain=chain,
        states=dict(Counter(r["state"] for r in calls)),
        campaign_credit=0,
    )
    assessment = raw / "role-assessment"
    case_report = read(assessment / "result.json")
    verdict = read(assessment / "review.json")
    require(
        verdict["report"] == sha(assessment / "result.json")
        and verdict["qualified"] == 0
        and case_report["campaign_credit"] == 0,
        "role assessment changed",
    )
    models.update(
        role_checks=case_report["calls"],
        role_verdict=verdict,
        interview=read(lab / "role-interview/review.json"),
        worksheet=read(raw / "worksheet/analysis.json"),
        decoder_performance=read(deps / "met4l-04/probe.json"),
    )
    host = read(deps / "host-before.json")["hardware"]
    entries = list_inputs(lab)
    index = lab / "manifest.json"
    locations = {
        "historical_study": "records/published/historical.json",
        "historical_all_arms": "records/complete-published/plan.json",
        "historical_all_verdict": "records/complete-published/analysis.json",
        "historical_all_launches": "records/complete-published/published-all.csv",
        "interview_command": "role-interview/command.json",
        "interview_review": "role-interview/review.json",
        "interview_tokens": "role-interview/observations/token-replay.json",
        "worksheet_plan": "records/worksheet/plan.json",
        "worksheet_tokens": "records/worksheet/token-replay.json",
        "worksheet_guards": "records/worksheet/analysis.json",
        "extra_policy_archive": "records/additional-exports/source.zip",
        "extra_policy_order": "records/additional-exports/plan.json",
        "extra_replay_aborted": "records/additional-exports/progress.json",
        "diagnostic_crossover": "records/disagreements/trace/analysis.json",
        "scoring_error": "records/disagreements/score-trace/analysis.json",
        "collision_coverage": "records/score-build-matrix/verdict.json",
        "scheduling_witness": "records/dispatch-sanity/result.json",
        "withdrawn": "records/repair/disqualification.json",
        "corrected_schedule": "records/repair/schedule.json",
        "corrected_inputs": "records/repair/plan.json",
        "replay_resumed": "jobs/replacement_frozen_resume122/continuation.json",
        "corrected_verdict": "records/repair/analysis.json",
        "corrected_table": "records/repair/replays.csv",
        "extra_replay_results": "records/repair/additional-exports.json",
        "extra_replay_table": "records/repair/additional-exports.csv",
        "baseline_commands": "records/baseline-01/outcomes.json",
        "baseline_failure": "records/baseline-01/command-1.log",
        "seed42_failure": "records/baseline-01/replay/process.log",
        "frozen_cpu": "records/baseline-01/reference.json",
        "survey": "prerequisites/host-before.json",
        "Apple_generation": "prerequisites/apple-01/probe.json",
        "decoder": "prerequisites/met4l-03/probe.json",
        "bounded_decoder": "prerequisites/met4l-04/probe.json",
        "model_roles": "records/role-assessment/result.json",
        "role_review": "records/role-assessment/review.json",
        "staged_decoder": "prerequisites/met4l-03/ssd-probe.json",
        "reproduction": "records/native-validation/build-summary.json",
        "clock_build": "records/native-validation/uptime-compiled.json",
        "earlier_cpu": "exact-cpu/bench/verification/evidence/launches.csv",
        "faults": "records/faults-01/verdict.json",
        "supervisor_restart": "records/monitor-drill/verdict.json",
        "negative_controls": "records/tables/adversarial.json",
        "cpu_replays": "records/replay30-audit/conclusion.json",
        "paired_schedule": "records/archived-timing/plan.json",
        "paired_result": "records/archived-timing/result.json",
        "paired_audit": "records/archived-probes/scorers.json",
        "completed_profiles": "records/archived-probes/result.json",
    }
    for n, candidate in (
        ("attribution", "records/attribution/analysis.json"),
        ("independent_cpu_replication", "records/replication30/comparison.json"),
        ("replication_control", "records/replication30/build/reference.json"),
        ("all_archive_scorers", "records/all-archive-scoring/verified.json"),
        ("updated_reference", "records/repaired-study/build/reference.json"),
        ("cpu_pause", "jobs/repaired_study/pause.json"),
        ("cpu_continuation", "jobs/repaired_study/continuation.json"),
        ("updated_results", "records/repaired-timing/result.json"),
        ("updated_score", "records/repaired-timing/verified.json"),
        ("updated_ablation", "records/repaired-attribution/analysis.json"),
        ("batch_width", "records/repaired-width/analysis.json"),
        ("untimed_queue_assignments", "records/assignment/analysis.json"),
        ("fusion_ablation", "records/repaired-joint/analysis-v2.json"),
        ("fusion_original", "records/repaired-joint/analysis.json"),
        ("fusion_arms_and_effects", "records/repaired-joint/effects-v2.csv"),
        ("compiler_plan", "records/fusion/plan.json"),
        ("compiler_verdict", "records/fusion/analysis.json"),
        ("suite", "jobs/suite_01/output.log"),
        ("capacity_fixture_correction", "jobs/capacity_fixture_fixed/output.log"),
    ):
        if candidate in entries:
            locations[n] = candidate
    require(all(item in entries for item in locations.values()), "receipt missing before indexing")
    seal_once(
        index,
        dict(schema=1, engine=current, sha256=entries, scope="Historical and diagnostic evidence only"),
    )
    tracked = REPO / "bench/metalswarm"
    evidence = {
        f.name: sha(f)
        for f in sorted(tracked.iterdir())
        if f.is_file() and f.suffix in (".csv", ".json") and f.name != "manifest.json"
    }
    report = dict(
        kind="Local preflight and archival CPU measurements",
        campaign_started=False,
        lab="~/MetalSwarm-lab",
        host=host,
        availability=read(deps / "access.json"),
        models=models,
        contract=sha(HERE / "contract.json"),
        specification=entries["prerequisites/specification.md"],
        reference=PIN,
        tree=CONTRACT["tree"],
        study=STUDY,
        prior_scorer=EXACT,
        diagnostic_engine=current,
        engine_tree=git(REPO, "rev-parse", current + ":tools/metalswarm"),
        frozen_digest=frozen["digest"],
        frozen_count=len(frozen["files"]),
        tracked_tables=evidence,
        crosschecks=checks,
        index=dict(file="manifest.json", sha256=sha(index), total=len(entries)),
        receipts={key: dict(file=value, sha256=entries[value]) for key, value in locations.items()},
    )
    seal_once(output, report)
    return report


def verify_lab(lab, manifest=None):
    lab = Path(lab).resolve()
    folder = REPO / "bench/metalswarm"
    info = read(manifest or folder / "manifest.json")
    require(sha(lab / "manifest.json") == info["index"]["sha256"], "evidence index changed")
    index = read(lab / "manifest.json")
    require(
        index["schema"] == 1
        and info["campaign_started"] is False
        and info["models"]["campaign_credit"] == 0
        and info["specification"] == index["sha256"]["prerequisites/specification.md"]
        and info["availability"] == read(lab / "prerequisites/access.json")
        and info["host"] == read(lab / "prerequisites/host-before.json")["hardware"]
        and index["engine"] == info["diagnostic_engine"]
        and info["reference"] == PIN
        and git(REPO, "rev-parse", PIN + "^{tree}") == info["tree"] == CONTRACT["tree"]
        and git(REPO, "rev-parse", index["engine"] + ":tools/metalswarm") == info["engine_tree"]
        and git(REPO, "rev-parse", "HEAD:tools/metalswarm") == info["engine_tree"]
        and not git(REPO, "status", "--porcelain", "--", "tools/metalswarm")
        and sha(HERE / "contract.json") == info["contract"],
        "reference, diagnostic source or contract changed",
    )
    require(
        all(index["sha256"].get(v["file"]) == v["sha256"] for v in info["receipts"].values()),
        "evidence receipt disagrees",
    )
    raw = check_files(lab, index["sha256"])
    require(raw == info["index"]["total"], "wrong evidence count")
    tables = check_files(folder, info["tracked_tables"])
    ref = read(lab / "records/baseline-01/reference.json")
    require(
        ref["digest"] == info["frozen_digest"]
        and ref["revision"] == PIN
        and len(ref["files"]) == info["frozen_count"],
        "wrong frozen reference",
    )
    verify_manifest(ref, full=True)
    with Journal(lab / "records/model-rehearsal", readonly=True) as journal:
        require(journal.chain() == info["models"]["chain"], "model rehearsal log changed")
    checks = recheck_studies(lab)
    require(checks == info["crosschecks"], "recomputed outcomes changed")
    return dict(
        raw_files=raw,
        crosschecks=checks,
        tracked_tables=tables,
        frozen_files=len(ref["files"]),
        status="diagnostic evidence matches",
        campaign_credit=False,
    )
