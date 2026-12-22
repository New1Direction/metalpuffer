"""Local evidence manifest and independent verification for this historical diagnostic lab."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from .archive import STUDY
from .common import CONTRACT, EXACT, HERE, PIN, REPO, git, read, require, seal, sha
from .store import Journal
from .workspace import verify_manifest


def list_inputs(lab):
    """Includes failures, job drivers, outcomes and diagnostic artifacts, never credentials or weights."""
    lab = Path(lab).resolve()
    receipt = {}
    for name in ("records", "jobs", "prerequisites", "exact-cpu/bench/verification/evidence"):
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
    require(all(not p.stat().st_size for p in raw.rglob("*-wal")), "checkpoint evidence journals first")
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
        decoder_performance=read(deps / "met4l-04/probe.json"),
    )
    host = read(deps / "host-before.json")["hardware"]
    entries = list_inputs(lab)
    index = lab / "manifest.json"
    seal(
        index,
        dict(schema=1, engine=current, sha256=entries, scope="Historical and diagnostic evidence only"),
    )
    locations = {
        "historical_study": "records/published/historical.json",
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
        ("suite", "jobs/suite_01/output.log"),
    ):
        if candidate in entries:
            locations[n] = candidate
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
        index=dict(file="manifest.json", sha256=sha(index), total=len(entries)),
        receipts={key: dict(file=value, sha256=entries[value]) for key, value in locations.items()},
    )
    seal(output, report)
    return report


def verify_lab(lab, manifest=None):
    lab = Path(lab).resolve()
    folder = REPO / "bench/metalswarm"
    info = read(manifest or folder / "manifest.json")
    require(sha(lab / "manifest.json") == info["index"]["sha256"], "evidence index changed")
    index = read(lab / "manifest.json")
    require(
        index["engine"] == info["diagnostic_engine"]
        and info["reference"] == PIN
        and git(REPO, "rev-parse", PIN + "^{tree}") == info["tree"] == CONTRACT["tree"]
        and git(REPO, "rev-parse", index["engine"] + ":tools/metalswarm") == info["engine_tree"]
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
    require(ref["digest"] == info["frozen_digest"] and ref["revision"] == PIN, "wrong frozen reference")
    verify_manifest(ref, full=True)
    with Journal(lab / "records/model-rehearsal", readonly=True) as journal:
        require(journal.chain() == info["models"]["chain"], "model rehearsal log changed")
    return dict(
        raw_files=raw,
        tracked_tables=tables,
        frozen_files=len(ref["files"]),
        status="diagnostic evidence matches",
        campaign_credit=False,
    )
