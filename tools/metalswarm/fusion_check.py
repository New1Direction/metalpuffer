"""Untimed compiler qualification using actual archived policies, never model or campaign credit."""

from __future__ import annotations

import secrets
import time
from pathlib import Path

from .bench import archive_replay
from .common import MACHINE, PIN, REPO, digest, git, lock, read, require, seal, sha
from .legacy_replay import check_one, readiness
from .monitor import problems, sample
from .quarantine import admissible
from .recipes import PACKED, SCORER, edit, prepare_sources
from .report import export_table
from .validate import OFFSET, N, episodes, policy
from .workspace import build_cpu, discard_tree, source_check, verify_manifest, worktree

PROGRAMS = (
    ("fuse1 qzhg z h g state mix head", 4, 2, "sparse"),
    ("fuse2 qzh z h state qg g mix head", 8, 3, "sparse"),
    ("fuse4 qg g qh h qz z state mix head", 16, 2, "dense"),
)


def cases(records):
    """Include two linearly similar collision witnesses and very different game lengths."""
    study = records / "replication30"
    extra = records / "additional-exports"
    plans = read(extra / "plan.json")["rows"]
    sources = []
    for key in ("150", "182"):
        location = records / "repair-witness/inputs" / key
        sources.append((plans[int(key)]["seed"], location))
    for seed in (266002, 265011):
        (item,) = [p for p in plans if p["seed"] == seed]
        key = f"{item['position']:03d}"
        require(
            read(extra / "receipts" / (key + ".json"))["state"] == "verified", "missing earlier reference"
        )
        sources.append((seed, extra / "inputs" / key))
    ref = read(study / "build/reference.json")
    require(ref["revision"] == PIN, "incorrect launch comparator")
    verify_manifest(ref, full=True)
    return ref, sources


def recipes():
    return [
        edit(PACKED, dict(projection=program, lanes=lanes, optimization=opt, encoder=encoder))
        for program, lanes, opt, encoder in PROGRAMS
    ]


def prepare(records, dest):
    engine = source_check()
    require(
        not git(REPO, "status", "--porcelain", "--", "tools/metalswarm"), "commit engine before building"
    )
    ref, sources = cases(records)
    builds = []
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    (dest / "trees").mkdir()
    uid = secrets.token_hex(5)
    for idx, recipe in enumerate(recipes()):
        name = f"p{idx}"
        folder = dest / name
        branch = f"metalswarm/fusion-{uid}/{name}"
        folder.mkdir()
        with lock(MACHINE, wait=True):
            tree = worktree(dest / "trees" / name, engine, branch)
            paths = prepare_sources(tree, recipe)
            require(
                paths == ["bench/metalswarm/candidate.json", str(SCORER / "policy.h")],
                "kernel scope violation",
            )
            git(tree, "add", "--", *paths)
            git(tree, "commit", "-q", "-m", "Check schedule generation for archived CPU policies " + name)
            revision = git(tree, "rev-parse", "HEAD")
            require(
                git(tree, "diff", "--name-only", engine, revision).splitlines() == paths,
                "kernel patch drift",
            )
            seal(
                folder / "schedule.patch",
                git(tree, "format-patch", "-1", "--stdout", revision, binary=True),
            )
            binaries = build_cpu(Path(ref["root"]), folder / "packed", recipe, source=tree / SCORER)
            builds.append(
                dict(
                    name=name,
                    revision=revision,
                    branch=branch,
                    recipe=recipe,
                    source=sha(tree / SCORER / "policy.h"),
                    patch=sha(folder / "schedule.patch"),
                    check=binaries["check"][0],
                    release=binaries["release"][0],
                )
            )
            discard_tree(dest, tree)
    trials = []
    for index, (seed, source) in enumerate(sources):
        stats = episodes(source / "episodes.csv.gz")
        for build in builds:
            target = dest / build["name"] / "inputs" / f"{index:03d}"
            seal(target / "net.mpw", (source / "net.mpw").read_bytes())
            seal(target / "episodes.csv.gz", (source / "episodes.csv.gz").read_bytes())
        trials.append(
            dict(
                position=index,
                seed=seed,
                eval_seed=seed + OFFSET,
                policy=policy(source / "net.mpw"),
                games=stats["games"],
                decisions=stats["decisions"],
                score=stats["score"],
            )
        )
    plan = dict(engine=engine, reference=ref["digest"], eligible=False, builds=builds, rows=trials)
    seal(dest / "plan.json", plan)
    return plan


def verify_plan(records, dest):
    ref, sources = cases(records)
    plan = read(dest / "plan.json")
    require(
        not plan["eligible"]
        and ref["digest"] == plan["reference"]
        and len(plan["rows"]) == len(sources)
        and len(plan["builds"]) == len(PROGRAMS),
        "changed compiler proof",
    )
    for idx, (recipe, build) in enumerate(zip(recipes(), plan["builds"], strict=True)):
        name = f"p{idx}"
        base = dest / name
        revision = build["revision"]
        admissible(base / "packed/release", base / "packed/check")
        require(
            build["name"] == name
            and build["recipe"] == recipe
            and git(REPO, "rev-parse", revision + "^") == plan["engine"]
            and git(REPO, "diff", "--name-only", plan["engine"], revision).splitlines()
            == ["bench/metalswarm/candidate.json", str(SCORER / "policy.h")]
            and digest(git(REPO, "show", revision + ":" + str(SCORER / "policy.h"), binary=True))
            == build["source"]
            and sha(base / "schedule.patch") == build["patch"]
            and sha(base / "packed/release") == build["release"]
            and sha(base / "packed/check") == build["check"],
            "kernel build changed",
        )
        for n, ((seed, source), row) in enumerate(zip(sources, plan["rows"], strict=True)):
            target = base / "inputs" / f"{n:03d}"
            data = episodes(target / "episodes.csv.gz")
            require(
                row["position"] == n
                and row["seed"] == seed
                and row["eval_seed"] == seed + OFFSET
                and row["policy"] == policy(target / "net.mpw") == policy(source / "net.mpw")
                and row["games"] == data["games"] == episodes(source / "episodes.csv.gz")["games"]
                and data["decisions"] == row["decisions"]
                and data["score"] == row["score"],
                "kernel schedule or input drift",
            )
    return ref, plan


def verify(records, dest):
    ref, plan = verify_plan(records, dest)
    rows = []
    for build in plan["builds"]:
        target = dest / build["name"]
        for item in plan["rows"]:
            key = f"{item['position']:03d}"
            before = read(target / "resources" / (key + ".json"))["before"]
            require(not problems(before, timing=False), "unsafe resource state")
            proof = check_one(item, target, Path(ref["root"]), target / "packed", variant=build["recipe"])
            rows.append(
                proof
                | dict(
                    implementation=build["revision"],
                    program=build["recipe"]["projection"],
                    lanes=build["recipe"]["lanes"],
                    encoder=build["recipe"]["encoder"],
                    optimization=build["recipe"]["optimization"],
                )
            )
    result = dict(
        kind="Typed NEON schedule compiler qualification",
        eligible=False,
        training_launches=0,
        timed=False,
        agent_credit=0,
        plan=sha(dest / "plan.json"),
        programs=len(plan["builds"]),
        source_policies=len(plan["rows"]),
        independent_audits=len(rows),
        checked_games=N * len(rows),
        checked_decisions=sum(r["decisions"] for r in rows),
        distinct_games=N * len(plan["rows"]),
        distinct_decisions=sum(r["decisions"] for r in plan["rows"]),
        mismatches=0,
    )
    return result, rows


def run(records, dest, *, prepare_only=False, resume=False, audit=False, timeout=7200):
    records, dest = [Path(x).expanduser().resolve() for x in (records, dest)]
    end = time.monotonic() + timeout
    if audit:
        result, _ = verify(records, dest)
        require(result == read(dest / "analysis.json"), "kernel analysis drift")
        return result
    require(timeout > 0, "invalid diagnostic timeout")
    with lock(dest.parent / ("." + dest.name + ".lock")):
        if not resume:
            plan = prepare(records, dest)
            if prepare_only:
                return dict(
                    eligible=False,
                    builds=len(plan["builds"]),
                    policies=len(plan["rows"]),
                    plan=sha(dest / "plan.json"),
                )
        ref, plan = verify_plan(records, dest)
        require(
            source_check() == plan["engine"]
            and not git(REPO, "status", "--porcelain", "--", "tools/metalswarm"),
            "compiler engine moved",
        )
        for build in plan["builds"]:
            folder = dest / build["name"]
            for row in plan["rows"]:
                key = f"{row['position']:03d}"
                output = folder / "replays" / key
                if not output.exists():
                    require(time.monotonic() < end, "compiler check time limit")
                    before = readiness(dest, end)
                    archive_replay(
                        ref,
                        folder / "packed/check",
                        folder / "packed/release",
                        folder / "inputs" / key,
                        output,
                        row["seed"],
                        variant=build["recipe"],
                    )
                    seal(
                        folder / "resources" / (key + ".json"),
                        dict(before=before, after=sample(dest, 0.25, pressure=False)),
                    )
                check_one(row, folder, Path(ref["root"]), folder / "packed", variant=build["recipe"])
        result, rows = verify(records, dest)
        export_table(dest / "replays.csv", rows)
        seal(dest / "analysis.json", result)
        return result
