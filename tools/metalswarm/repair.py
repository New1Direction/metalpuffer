"""A new, explicitly untimed experiment after an earlier scorer was disqualified.

Keep and verify the aborted prefix and its three failed receipts. Finish the
never-started original queue comparisons. Validate a *different* scorer on
all 400 launches against original queue outputs and a fresh independent
split/unsplit evaluation, with bitwise probes on every live decision.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from .collision import (
    CASES,
    FAILED,
    PREFIX,
    game_differences,
    verify_matrix,
    verify_traces,
)
from .common import (
    MACHINE,
    REPO,
    Blocked,
    digest,
    git,
    lock,
    read,
    require,
    run,
    seal,
    sha,
)
from .legacy_replay import (
    aggregation,
    check_one,
    load_study,
    readiness,
    run_slots,
    verify_cohort,
)
from .monitor import problems, sample
from .published_pairs import verify_all
from .quarantine import RETIRED, admissible
from .queue_load import characterize
from .recipes import BASE, PACKED
from .report import export_table
from .validate import N, episodes, policy, reconcile
from .workspace import build_cpu, source_check, verify_manifest


def file_spec(frozen, src, folder, seed, packed=None):
    return dict(
        reference=str(frozen),
        trainer=str(frozen),
        config=BASE,
        seed=seed,
        folder=str(folder / "queue.csv.gz"),
        archived_policy=str(src / "net.mpw"),
        scorer_path=str(packed / "release") if packed else None,
    )


def queue_evidence(spec, folder, item):
    result = read(folder / "queue-result.json")
    out = folder / "queue.csv.gz"
    stats = episodes(out)
    reconcile(stats, result)
    require(
        read(folder / "queue.json") == spec
        and result["episode_sha256"] == sha(out)
        and result["seed"] == item["eval_seed"]
        and policy(spec["archived_policy"]) == item["policy"]
        and (result["hidden"], result["layers"]) == (32, 1),
        "queue receipt mismatch",
    )
    return stats


def prefix(extra, prior, frozen, retired):
    """Never restart a historical failure, even if the replacement later succeeds."""
    expected = [f"{i:03d}" for i in range(PREFIX)]
    require(
        read(extra / "progress.json") == dict(verified=PREFIX - len(FAILED), failed=FAILED, total=330)
        and sorted(p.stem for p in (extra / "receipts").glob("*.json")) == expected
        and sorted(p.name for p in (extra / "replays").iterdir()) == expected
        and not (extra / "analysis.json").exists(),
        "historical prefix was changed",
    )
    receipts = []
    for key in expected:
        item = prior["rows"][int(key)]
        folder = extra / "replays" / key
        receipt = extra / "receipts" / (key + ".json")
        info = read(receipt)
        require(
            info["identity"] == item["policy"] and not problems(info["before"], timing=False),
            "changed historical identity",
        )
        spec = file_spec(frozen, extra / "inputs" / key, folder, item["seed"], retired)
        game = queue_evidence(spec, folder, item)
        if key in FAILED:
            require(
                info["state"] == "failed"
                and info["error"] == "ordered reference episodes differ"
                and game["games"] != item["games"]
                and not (folder / "verdict.json").exists(),
                "missing failed comparison",
            )
        else:
            proof = check_one(item, extra, frozen, retired)
            require(
                info["state"] == "verified" and info["hash"] == proof["receipt"], "damaged original proof"
            )
        receipts.append(
            [key, sha(receipt), sha(folder / "queue.csv.gz"), sha(folder / "queue-result.json")]
        )
    return digest(receipts)


def setup(root, dest, *, create=False):
    study = root / "replication30"
    extra = root / "additional-exports"
    published = root / "complete-published"
    ref, retired, prior = load_study(study, extra)
    frozen = Path(ref["root"])
    total, rows = verify_all(study, published)
    require(total == read(published / "analysis.json"), "incomplete other release arms")
    trace = verify_traces(root, prior, ref)
    matrix = verify_matrix(root)
    proof = prefix(extra, prior, frozen, retired)
    packed = dest / "packed"
    if create:
        dest.mkdir(mode=0o700, parents=True, exist_ok=False)
        with lock(MACHINE, wait=True):
            build_cpu(frozen, packed, PACKED)
        verify_manifest(ref, full=True)
    admissible(packed / "release", packed / "check")
    builds = {key: sha(packed / key) for key in ("release", "check")}
    earlier = (
        not create and read(dest / "schedule.json")["engine"] == "808be4f93ec8679730a568a482acc82242e8feb5"
    )
    message = "Frozen collision regression passed for 4 lanes" + ("" if earlier else " and 3 witnesses")
    require(
        builds == matrix["lanes4-O2"]
        and (dest / "packed-build.log").read_text().splitlines() == [message] * 2,
        "clean rebuild differs",
    )
    choices = []
    remaining = 0
    for r in rows:
        first = r["phase"] == "axis_pairs" and r["original_arm"] == "p3v2"
        if first:
            source = study / "published" / str(r["seed"])
        else:
            source = published / "inputs" / f"{remaining:03d}"
            remaining += 1
        require(
            policy(source / "net.mpw") == r["policy"]
            and episodes(source / "episodes.csv.gz")["games"] == r["games"],
            "wrong released source",
        )
        choices.append((source, r))
    require(remaining == 40 and len(choices) == 70, "release coverage")
    schedule = dict(
        kind="Replacement CPU scorer, archived inputs only",
        eligible=False,
        training_launches=0,
        prior_plan=sha(extra / "plan.json"),
        published_plan=sha(published / "plan.json"),
        retired=RETIRED,
        original_failures=FAILED,
        original_receipts=proof,
        first_unstarted_queue=PREFIX,
        reference=ref["digest"],
        trace=digest(trace),
        matrix=matrix,
        scorer=builds["release"],
        probe=builds["check"],
        engine=source_check(),
        order=[
            dict(position=i, seed=r["seed"], policy=r["policy"], original_games=r["games"])
            for i, r in enumerate(prior["rows"] + rows)
        ],
    )
    if create:
        seal(dest / "schedule.json", schedule)
    saved = read(dest / "schedule.json")
    require(
        saved == schedule | dict(engine=saved["engine"]) and len(saved["order"]) == 400,
        "repair schedule differs",
    )
    return ref, prior, choices, saved


def complete_queues(extra, dest, ref, prior, deadline):
    """Launch a frozen original queue only if no attempt exists for that position."""
    frozen = Path(ref["root"])
    for item in prior["rows"][PREFIX:]:
        key = f"{item['position']:03d}"
        folder = dest / "queues" / key
        spec = file_spec(frozen, extra / "inputs" / key, folder, item["seed"])
        if folder.exists():
            require((folder / "receipt.json").exists(), "retained interrupted queue " + key)
            continue
        if time.monotonic() >= deadline:
            raise Blocked("queue window ended before " + key)
        before = readiness(dest, deadline)
        with lock(MACHINE, wait=True) as handle:
            verify_manifest(ref)
            folder.mkdir(parents=True, exist_ok=False)
            seal(folder / "queue.json", spec)
            run(
                [sys.executable, "-B", "-m", "tools.metalswarm.timed", folder / "queue.json"],
                REPO,
                folder / "queue-result.json",
                timeout=90,
                pass_fds=(handle.fileno(),),
            )
        stats = queue_evidence(spec, folder, item)
        seal(
            folder / "receipt.json",
            dict(
                position=item["position"],
                identity=item["policy"],
                before=before,
                after=sample(dest, 0.25, pressure=False),
                games=stats["games"],
                result=sha(folder / "queue-result.json"),
            ),
        )


def preserve(src, dst, create):
    if create and not dst.exists():
        seal(dst, src.read_bytes())
    require(not dst.stat().st_mode & 0o222 and sha(src) == sha(dst), "changed replacement input")


def materialize(root, dest, ref, prior, choices, schedule, *, create=False):
    """Old and frozen game hashes are different fields, even on matches."""
    extra = root / "additional-exports"
    rows = []
    mismatches = []

    def add(item, source, truth, stats, origin):
        index = len(rows)
        folder = dest / "inputs" / f"{index:03d}"
        preserve(source / "net.mpw", folder / "net.mpw", create)
        preserve(truth, folder / "episodes.csv.gz", create)
        row = dict(
            position=index,
            cohort=origin,
            seed=item["seed"],
            eval_seed=item["eval_seed"],
            phase=item["phase"],
            original_arm=item["original_arm"],
            rollouts=item["rollouts"],
            policy=item["policy"],
            archive_member=item.get("archive_member", item.get("source")),
            archive_match=stats["games"] == item["games"],
        )
        for field in ("games", "score", "frames", "decisions", "truncated"):
            row["archive_" + field] = item[field]
            row[field] = stats[field]
        require(
            policy(folder / "net.mpw") == row["policy"]
            and schedule["order"][index]
            == dict(
                position=index, seed=row["seed"], policy=row["policy"], original_games=row["archive_games"]
            ),
            "policy order changed",
        )
        rows.append(row)
        if not row["archive_match"]:
            differences = game_differences(source / "episodes.csv.gz", truth)
            require(origin == "local" and differences, "missing differing lanes")
            mismatches.append(
                dict(
                    position=index,
                    seed=item["seed"],
                    policy=item["policy"],
                    original_arm=item["original_arm"],
                    differences=differences,
                )
            )

    expected = [f"{i:03d}" for i in range(PREFIX, 330)]
    require(sorted(p.name for p in (dest / "queues").iterdir()) == expected, "missing frozen comparisons")
    for item in prior["rows"]:
        key = f"{item['position']:03d}"
        previous = item["position"] < PREFIX
        source = extra / "inputs" / key
        output = (extra / "replays" if previous else dest / "queues") / key
        spec = file_spec(
            Path(ref["root"]),
            source,
            output,
            item["seed"],
            root / "replication30/packed" if previous else None,
        )
        stats = queue_evidence(spec, output, item)
        if not previous:
            receipt = read(output / "receipt.json")
            require(
                receipt["position"] == item["position"]
                and receipt["identity"] == item["policy"]
                and receipt["games"] == stats["games"]
                and receipt["result"] == sha(output / "queue-result.json")
                and not problems(receipt["before"], timing=False),
                "bad original queue record",
            )
        add(item, source, output / "queue.csv.gz", stats, "local")
    verify_cohort(rows)
    for source, r in choices:
        add(r, source, source / "episodes.csv.gz", episodes(source / "episodes.csv.gz"), "published")
    require(len({r["policy"] for r in rows}) == 270 and len(rows) == 400, "wrong distinct policy count")
    reasons = dict(
        kind="Earlier direct physics scorer is disqualified",
        eligible=False,
        timed_claims_withdrawn=True,
        binaries=RETIRED,
        original_failed=FAILED,
        previously_verified=PREFIX - len(FAILED),
        previously_unstarted=330 - PREFIX,
        comparisons=330,
        disagreeing_launches=len(mismatches),
        disagreeing_policies=len({m["policy"] for m in mismatches}),
        differing_episode_records=sum(len(m["differences"]) for m in mismatches),
        unequal_scores=sum(
            d["archived"]["score"] != d["frozen"]["score"] for m in mismatches for d in m["differences"]
        ),
        records=mismatches,
        first_differences=read(root / "disagreements/trace/analysis.json"),
    )
    plan = dict(
        engine=schedule["engine"],
        scorer=schedule["scorer"],
        probe=schedule["probe"],
        rows=rows,
        schedule=sha(dest / "schedule.json"),
        disqualification=digest(reasons),
    )
    for name, value in (("disqualification.json", reasons), ("plan.json", plan)):
        target = dest / name
        if create and not target.exists():
            seal(target, value)
        require(read(target) == value, "changed repair record " + name)
    return plan, reasons


def audit_result(dest, ref, prior, plan, reasons, *, create=False):
    require(
        read(dest / "progress.json") == dict(verified=400, failed=[], total=400), "incomplete repair trials"
    )
    expected = [f"{i:03d}" for i in range(400)]
    require(
        sorted(p.name for p in (dest / "replays").iterdir()) == expected
        and sorted(p.stem for p in (dest / "receipts").glob("*.json")) == expected,
        "replacement replay count changed",
    )
    rows = []
    for item in plan["rows"]:
        key = f"{item['position']:03d}"
        proof = read(dest / "receipts" / (key + ".json"))
        require(
            proof["state"] == "verified"
            and proof["identity"] == item["policy"]
            and not problems(proof["before"], timing=False),
            "missing replacement receipt " + key,
        )
        trial = check_one(item, dest, Path(ref["root"]), dest / "packed")
        require(proof["hash"] == trial["receipt"], "incorrect corrected verdict hash")
        rows.append(trial)
    primary = rows[:330]
    supplemental = aggregation(primary, prior["logged_updates"])
    supplemental["logged_rollouts"] = supplemental.pop("logged_updates")
    supplemental.update(
        archive_disagreements=reasons["disagreeing_launches"],
        scorer=plan["scorer"],
        scorer_audit="replacement vs frozen judge, original disagreements retained",
    )
    occupancy, load_rows = characterize(dest, primary)
    unique = {r["policy"]: r for r in rows}
    result = dict(
        kind="Untimed replacement scorer audit only",
        eligible=False,
        training_launches=0,
        implementation=plan["engine"],
        schedule=plan["schedule"],
        reference=ref["digest"],
        release=plan["scorer"],
        probe=plan["probe"],
        disqualification=plan["disqualification"],
        repaired_replays=len(rows),
        games=N * len(rows),
        decisions=sum(r["decisions"] for r in rows),
        distinct_policies=len(unique),
        unique_games=N * len(unique),
        unique_decisions=sum(r["decisions"] for r in unique.values()),
        repeated_pairs=len(rows) - len(unique),
        published=len(rows[330:]),
        local=len(primary),
        mismatches_vs_frozen=0,
        archived_disagreements=reasons["disagreeing_launches"],
        witnesses=len(CASES),
        retired_study_status="disqualified",
        new_holdout_pairs=0,
    )
    for name, data in (
        ("additional-exports", supplemental),
        ("archive-workload", occupancy),
        ("analysis", result),
    ):
        target = dest / (name + ".json")
        if create and not target.exists():
            seal(target, data)
        require(read(target) == data, "changed repair verdict " + name)
    if create:
        for name, table in (
            ("replays", rows),
            ("additional-exports", primary),
            ("archive-workload", load_rows),
        ):
            target = dest / (name + ".csv")
            if not target.exists():
                export_table(target, table)
    return result, rows, supplemental, occupancy, load_rows, reasons


def verify_repair(root, dest):
    root, dest = [Path(x).expanduser().resolve() for x in (root, dest)]
    ref, prior, choices, schedule = setup(root, dest)
    plan, reasons = materialize(root, dest, ref, prior, choices, schedule)
    return audit_result(dest, ref, prior, plan, reasons)


def repair(root, dest, *, prepare=False, resume=False, timeout=28800):
    root, dest = [Path(x).expanduser().resolve() for x in (root, dest)]
    require(
        timeout > 0 and not git(REPO, "status", "--porcelain", "--", "tools/metalswarm"),
        "use clean committed repair code",
    )
    deadline = time.monotonic() + timeout
    with lock(dest.parent / ("." + dest.name + ".lock")):
        ref, prior, choices, schedule = setup(root, dest, create=not resume)
        require(schedule["engine"] == source_check(), "different runner")
        if prepare:
            return dict(
                eligible=False,
                scheduled=len(schedule["order"]),
                new_queue=330 - PREFIX,
                plan=sha(dest / "schedule.json"),
                archival_status="disqualified",
            )
        complete_queues(root / "additional-exports", dest, ref, prior, deadline)
        plan, reasons = materialize(root, dest, ref, prior, choices, schedule, create=True)
        if not (dest / "analysis.json").exists():
            run_slots(ref, dest / "packed", plan, dest, deadline - time.monotonic())
        verify_manifest(ref, full=True)
        return audit_result(dest, ref, prior, plan, reasons, create=True)[0]
