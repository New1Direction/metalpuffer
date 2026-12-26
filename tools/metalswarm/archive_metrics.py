"""Reconstruct the reference's four-lane workloads directly from ordered episode records."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from statistics import fmean

from .common import PIN, digest, read, require, sha
from .statistics import stage_budgets, summary
from .validate import episode_bytes, episodes


def lane_workload(file):
    # queue.c takes a group from a single counter. The original 4-lane forward
    # still runs all four slots until the last episode in the group terminates.
    data = episode_bytes(file)
    counts = [int(row["steps"]) for row in csv.DictReader(io.StringIO(data.decode("ascii")))]
    require(len(counts) == 1024 and min(counts) > 0 and max(counts) <= 36000, "invalid episode length")
    active = sum(counts)
    widths = [max(counts[k : k + 4]) for k in range(0, 1024, 4)]
    padded = 4 * sum(widths)
    return dict(
        active=active,
        padded=padded,
        idle=padded - active,
        inactive_percent=100 * (padded - active) / padded,
        slowest_group=max(widths),
        group_p95=summary(widths)["p95"],
        groups=len(widths),
    )


def collect(source, replays=None):
    """Without rerunning training, require agreement of archive, ordered records and replay."""
    source = Path(source)
    record = read(source / "historical.json")
    require(record["release"] == PIN and record["kind"] == "archive audit only", "unrecognized corpus")
    values, observed = [], []
    require(
        sorted(row["seed"] for row in record["rows"]) == list(range(263201, 263231)), "incomplete cohort"
    )
    for row in record["rows"]:
        seed = row["seed"]
        base = source / str(seed)
        file = base / "episodes.csv.gz"
        check = episodes(file)
        require(
            all(row[k] == value for k, value in check.items()) and sha(base / "net.mpw") == row["policy"],
            "archive differs from recorded seed",
        )
        counters = lane_workload(file)
        require(counters["active"] == row["decisions"], "lane accounting mismatch")
        values.append(
            row
            | counters
            | dict(
                overhead_ms=row["exit_ms"] - row["engine_ms"],
                score_per_million_steps=row["score"] * 1e6 / row["steps"],
            )
        )
        if not replays:
            continue
        folder = Path(replays) / str(seed)
        result = read(folder / "verdict.json")
        audit = read(folder / "audit/audit.json")
        require(
            result["seed"] == seed and result["policy"] == row["policy"] and result["timed"] is False,
            "wrong replay type, seed or model",
        )
        require(
            audit == result["audit"]
            and audit["audit"] is True
            and audit["probe"] is True
            and audit["decisions_checked"] == check["decisions"]
            and audit["ordered_games"] == check["games"],
            "reference evidence drift",
        )
        cv = read(folder / "audit/reference.json")
        require(
            cv["original_identical"] is True
            and cv["episode_sha256"] == sha(folder / "audit/reference.csv.gz")
            and cv["seed"] == seed + 7000000
            and cv["episode_sha256"] == audit["reference_sha256"],
            "reference revalidation failed",
        )
        for arm in ("queue", "packed", "audit/reference"):
            file = folder / (arm + ".csv.gz")
            require(digest(episode_bytes(file)) == row["games"], "ordered episodes differ")
            if arm != "audit/reference":
                replay_stats = read(folder / (arm + "-result.json"))
                require(
                    replay_stats["episode_sha256"] == sha(file)
                    and replay_stats["seed"] == seed + 7000000
                    and result["runs"][arm] == check | {"identical": True},
                    "arm differs from archive",
                )
        probe = audit["lockstep"]
        from .bench import lockstep_rows

        require(
            probe["file_sha256"] == sha(folder / "audit/lockstep.bin")
            and probe["lanes"] == 1024
            and probe["identical"]
            and lockstep_rows(folder / "audit/lockstep.bin") == episode_bytes(base / "episodes.csv.gz"),
            "lockstep evidence changed",
        )
        observed.append(
            dict(
                seed=seed,
                score=check["score"],
                games=check["games"],
                policy=row["policy"],
                episodes=check["episodes"],
                decisions=check["decisions"],
                audit_ms=audit["audit_ms"],
                crosscheck_ms=audit["reference_ms"],
                probe_sha256=probe["probe_sha256"],
                scorer_sha256=result["scorer_sha256"],
                verdict_sha256=sha(folder / "verdict.json"),
            )
        )
    padded = sum(r["padded"] for r in values)
    active = sum(r["active"] for r in values)
    report = dict(
        source=record["revision"],
        reference=record["release"],
        table_sha256=record["table"],
        kind="Historical training timings and independent archived-policy replay only",
        policies=len(values),
        score=fmean(r["score"] for r in values),
        stages=stage_budgets(values),
        successes=sum(r["score"] >= 700 for r in values),
        episodes=sum(r["episodes"] for r in values),
        truncated=sum(r["truncated"] for r in values),
        lane_slots=padded,
        decisions=active,
        inactive_slots=padded - active,
        inactive_percent=100 * (padded - active) / padded,
        inactive_percent_by_policy=summary([r["inactive_percent"] for r in values]),
        verified=len(observed),
        audit_cost=stage_budgets(observed).get("audit_ms"),
    )
    return report, values, observed


def verified_semantics(source, replays, tables):
    """Authenticate each receipt against its own path and timing before comparing runs."""
    from .common import finite

    facts, _, refreshed = collect(source, replays)
    with (tables / "replays.csv").open() as fp:
        stored = list(csv.DictReader(fp))
    identities = []
    for raw, recomputed in zip(stored, refreshed, strict=True):
        require(raw == {k: str(v) for k, v in recomputed.items()}, "CSV does not match its own raw replay")
        seed = str(recomputed["seed"])
        output = replays / seed
        record = read(output / "verdict.json")
        audit = record["audit"]
        cmd = audit["command"]
        require(
            cmd[3] == "mpw:" + str(source / seed / "net.mpw")
            and cmd[14] == str(output / "audit/reference.csv.gz"),
            "incorrect replay path",
        )
        require(
            audit["audit_ms"] == recomputed["audit_ms"]
            and audit["reference_ms"] == recomputed["crosscheck_ms"]
            and finite(audit["lockstep"]["seconds"], "probe duration") > 0
            and 0 < audit["reference_ms"] <= audit["audit_ms"],
            "invalid audit timers",
        )
        # Absolute paths and durations describe this particular invocation.
        cmd[3] = "mpw:{source}/" + seed + "/net.mpw"
        cmd[14] = "{replay}/" + seed + "/audit/reference.csv.gz"
        del audit["audit_ms"], audit["reference_ms"], audit["lockstep"]["seconds"]
        identities.append(dict(seed=int(seed), semantic_sha256=digest(record)))
    require(len(identities) == 30 and facts["verified"] == 30, "replication cohort incomplete")
    return facts, identities


def replication_check(records):
    """Match every archival receipt after a separate build and CPU replay."""
    from .workspace import verify_manifest

    records = Path(records).resolve()
    again = records / "replication30"
    original = read(records / "baseline-01/reference.json")
    repeat = read(again / "build/reference.json")
    left = verify_manifest(original, full=True)
    right = verify_manifest(repeat, full=True)
    require(left != right and original["revision"] == repeat["revision"] == PIN, "no independent build")
    common = set(original["files"]) & set(repeat["files"])
    require(all(original["files"][x][0] == repeat["files"][x][0] for x in common), "frozen build changed")
    extra = sorted(set(original["files"]) - common)
    require(
        len(common) == len(repeat["files"])
        and set(extra)
        == {
            "bench/learning/build/gate/audit_metal",
            "bench/learning/build/gate/breakout_parity.mm",
            "bench/cross-platform/build/breakout_ref_strict.o",
        },
        "unexpected build coverage",
    )
    scorer = {}
    for name in ("release", "check"):
        scorer[name] = sha(records / "baseline-01/packed" / name)
        require(scorer[name] == sha(again / "packed" / name), "independent packed binary changed")
    first, a = verified_semantics(records / "published", records / "replay30-audit", records / "tables")
    second, b = verified_semantics(again / "published", again / "replays", again / "tables")
    require(
        a == b and all(first[k] == second[k] for k in first if k != "audit_cost"),
        "independent replay changed a scientific outcome",
    )
    return dict(
        kind="Historical policies only, two separate builds",
        eligible=False,
        semantic_checks=a,
        scorers=scorer,
        shared_build_files=len(common),
        additional_original_gate_files=extra,
        games=second["episodes"],
        decisions=second["decisions"],
        unchanged=second["verified"],
        reference=PIN,
        receipts=[sha(p / "replays.csv") for p in (records / "tables", again / "tables")],
    )
