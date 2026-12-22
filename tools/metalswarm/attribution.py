"""Measure the behavior of the existing CPU scorer on fixed, archived policies.

This module cannot start a trainer, propose or promote a revision, or unseal a
holdout. Each study changes at most two CPU implementation factors.
"""

from __future__ import annotations

import random
import secrets
import time
from pathlib import Path

from .bench import independent, lockstep_rows
from .common import (
    MACHINE,
    MEASURING,
    PIN,
    REPO,
    atomic,
    git,
    lock,
    read,
    require,
    seal,
    sha,
)
from .contrast import (
    ARMS as ARMS,
)
from .contrast import (
    OFFSET as BLOCK_OFFSET,
)
from .contrast import (
    RANDOM_SEED,
    STANDARD,
    VARIANTS,
    precommit,
    study_name,
)
from .contrast import (
    contrasts as contrasts,
)
from .cpu_study import score_once, wait_for_idle
from .diagnostic_pause import RESUMABLE
from .monitor import sample
from .quarantine import admissible
from .recipes import SCORER, prepare_sources
from .report import export_table
from .score_audit import median_interval, resource_check
from .statistics import summary
from .validate import OFFSET, audit_games, episode_bytes, episodes, policy, reconcile
from .workspace import build_cpu, discard_tree, source_check, verify_manifest, worktree


def order_for(archive, count, series=STANDARD):
    precommit(series, count)
    require(
        count in (4, 8, 12, 16, 20, 24, 28)
        and archive["release"] == PIN
        and archive["kind"] == "archive audit only"
        and sorted(r["seed"] for r in archive["rows"]) == list(range(263201, 263231)),
        "need a published four-policy block",
    )
    rng = random.Random(RANDOM_SEED[series])
    offset = BLOCK_OFFSET[series]
    schedule = []
    for block in range(offset, offset + count, 4):
        labels = list(VARIANTS[series])
        rng.shuffle(labels)
        orders = [[labels[(i + k) % 4] for k in (0, 1, 3, 2)] for i in range(4)]
        rng.shuffle(orders)
        for sequence, r in zip(orders, archive["rows"][block : block + 4], strict=True):
            schedule.append(dict(seed=r["seed"], policy=r["policy"], games=r["games"], arms=sequence))
    return schedule


def build_block(root, frozen, engine, series=STANDARD):
    require(not git(REPO, "status", "--porcelain", "--", "tools/metalswarm"), "dirty engine")
    uid = secrets.token_hex(5)
    (root / "trees").mkdir()
    builds = {}
    for name, cfg in VARIANTS[series].items():
        branch = f"metalswarm/diagnostics/{uid}/{name}"
        tree = worktree(root / "trees" / name, engine, branch)
        files = prepare_sources(tree, cfg)
        require(
            set(files) <= {"bench/metalswarm/candidate.json", str(SCORER / "policy.h")},
            "changed application",
        )
        git(tree, "add", "--", *files)
        git(tree, "commit", "-q", "-m", "Characterize existing archival CPU mechanism " + name)
        revision = git(tree, "rev-parse", "HEAD")
        require(git(tree, "diff", "--name-only", engine, revision).splitlines() == files, "unexpected diff")
        folder = root / "builds" / name
        folder.mkdir(parents=True)
        seal(folder / "source.patch", git(tree, "format-patch", "-1", "--stdout", revision, binary=True))
        files = build_cpu(frozen, folder / "scorer", cfg, source=tree / SCORER)
        builds[name] = dict(
            revision=revision,
            branch=branch,
            release=files["release"][0],
            check=files["check"][0],
            patch=sha(folder / "source.patch"),
        )
        discard_tree(root, tree)
    return builds


def check_arm(folder, name, seed, source, receipt, series=STANDARD, reference=None):
    folder = Path(folder)
    src = Path(source) / str(seed)
    probe = folder / "builds" / name / "scorer" / "check"
    binary = probe.with_name("release")
    base = folder / str(seed) / name
    scored = base / "packed.csv.gz"
    params = read(base / "packed.json")
    result = read(base / "packed-result.json")
    original = src / "episodes.csv.gz"
    actual = audit_games(scored, original)
    reconcile(actual, result)
    require(
        params["config"] == VARIANTS[series][name]
        and (reference is None or params["reference"] == params["trainer"] == reference)
        and params["folder"] == str(scored)
        and params["seed"] == seed
        and params["scorer_path"] == str(binary)
        and params["archived_policy"] == str(src / "net.mpw")
        and sha(binary) == receipt["release"]
        and sha(probe) == receipt["check"]
        and result["seed"] == seed + OFFSET
        and result["episode_sha256"] == sha(scored)
        and 0 < result["cpu_seconds"] * 1e9 <= result["archive_eval_ns"],
        "arm drift",
    )
    ua = base / "audit"
    review = read(ua / "audit.json")
    ref = read(ua / "reference.json")
    checked = audit_games(ua / "reference.csv.gz", original)
    reconcile(checked, ref)
    trace = review["lockstep"]
    require(
        review["probe"] is True
        and review["audit"] is True
        and trace["identical"] is True
        and review["ordered_games"] == actual["games"]
        and ref["original_identical"] is True
        and ref["seed"] == seed + OFFSET
        and review["decisions_checked"] == actual["decisions"]
        and review["reference_sha256"] == ref["episode_sha256"] == sha(ua / "reference.csv.gz")
        and trace["probe_sha256"] == receipt["check"]
        and trace["file_sha256"] == sha(ua / "lockstep.bin")
        and lockstep_rows(ua / "lockstep.bin") == episode_bytes(original),
        "probe mismatch",
    )
    return result["archive_eval_ns"] / 1e6


IDLE_EXPIRED = "Blocked: diagnostic expired before the host was idle"


def schedule_log(out, plan):
    """Accept only an exact prefix and a chain of idle-timeout continuations."""
    parts = [out, *sorted(out.glob("segment-*"))]
    sequence = [(r["seed"], name) for r in plan["schedule"] for name in r["arms"]]
    results = []
    readings = []
    receipts = []
    prior = None
    for i, folder in enumerate(parts):
        if i:
            require(
                prior["issue"] in RESUMABLE and folder == out / f"segment-{i:04d}",
                "invalid continuation",
            )
            marker = read(folder / "start.json")
            require(
                marker["plan"] == sha(out / "plan.json")
                and marker["offset"] == len(results)
                and marker["parents"] == receipts,
                "continuation chain changed",
            )
        session = read(folder / "attempt.json")
        items = session["launches"]
        expected = sequence[len(results) : len(results) + len(items)]
        require(
            session["eligible"] is False and [(r["seed"], r["variant"]) for r in items] == expected,
            "unplanned or repeated launch",
        )
        sensors = read(folder / "resources.json")
        if items:
            resource_check(sensors, [], expected=expected)
        else:
            require(not any("step" in r for r in sensors), "unreported launch")
        readings.extend(sensors)
        results.extend(items)
        receipts.append(
            dict(
                first=len(results) - len(items),
                count=len(items),
                issue=session["issue"],
                starts=sha(folder / "start.json") if i else None,
                attempt=sha(folder / "attempt.json"),
                readings=sha(folder / "resources.json"),
            )
        )
        prior = session
    return receipts, results, readings


def resume_pending(ref, source, out, *, timeout):
    """A stopped diagnostic may finish previously unstarted arms. No measurements are overwritten."""
    out = Path(out).expanduser().resolve()
    src = Path(source).resolve()
    require(out.is_dir() and timeout > 0, "need an existing incomplete diagnostic")
    with lock(out / "continuation.lock"):
        plan = read(out / "plan.json")
        series = study_name(plan)
        receipts, prior, _ = schedule_log(out, plan)
        slots = plan["schedule"]
        require(
            receipts[-1]["issue"] in RESUMABLE
            and len(prior) < 4 * len(slots)
            and plan["eligible"] is False
            and not (out / "analysis.json").exists(),
            "only unstarted score arms after an idle timeout or pause are resumable",
        )
        require(
            plan["archive"] == sha(src / "historical.json")
            and ref["digest"] == plan["reference"]
            and slots == order_for(read(src / "historical.json"), len(slots), series),
            "different study",
        )
        frozen = verify_manifest(ref, full=True)
        head = source_check()
        require(
            not git(REPO, "status", "--porcelain", "--", "tools/metalswarm")
            and not git(
                REPO,
                "diff",
                "--name-only",
                plan["engine"],
                head,
                "--",
                *[
                    "tools/metalswarm/" + f
                    for f in (
                        "common.py",
                        "timed.py",
                        "bench.py",
                        "cpu_study.py",
                        "monitor.py",
                        "validate.py",
                        "recipes.py",
                        "fusion.py",
                        "contrast.py",
                        "diagnostic_pause.py",
                        "attribution.py",
                        "scorers",
                    )
                ],
            ),
            "diagnostic measurement path drift",
        )
        for name, b in plan["builds"].items():
            folder = out / "builds" / name
            admissible(folder / "scorer/release", folder / "scorer/check")
            require(
                b["patch"] == sha(folder / "source.patch")
                and all(b[k] == sha(folder / "scorer" / k) for k in ("release", "check")),
                "scorer changed",
            )
        for i, entry in enumerate(prior):
            seed, name = entry["seed"], entry["variant"]
            if i // 4 < len(prior) // 4:
                require(
                    check_arm(out, name, seed, src, plan["builds"][name], series, ref["root"])
                    == entry["ms"],
                    "prior timing drift",
                )
            else:
                # There is no independent audit until all four clocks for a policy finish.
                directory = out / str(seed) / name
                require(
                    not (directory / "audit").exists()
                    and read(directory / "packed-result.json")["archive_eval_ns"] / 1e6 == entry["ms"]
                    and audit_games(directory / "packed.csv.gz", src / str(seed) / "episodes.csv.gz")[
                        "games"
                    ]
                    == entry["games"],
                    "incomplete block drift",
                )
        for i, (seed, name) in enumerate((r["seed"], a) for r in slots for a in r["arms"]):
            if i >= len(prior):
                require(not (out / str(seed) / name).exists(), "unrecorded attempt cannot be retried")
        destination = out / f"segment-{len(receipts):04d}"
        destination.mkdir(mode=0o700)
        seal(
            destination / "start.json",
            dict(
                engine=head,
                plan=sha(out / "plan.json"),
                offset=len(prior),
                parents=receipts,
                timeout=timeout,
                created=time.time(),
            ),
        )
        return run_remaining(
            ref, src, out, frozen, slots, plan["builds"], destination, len(prior), timeout, series
        )


def audit_block(ref, source, out):
    out = Path(out).resolve()
    source = Path(source).resolve()
    plan = read(out / "plan.json")
    series = study_name(plan)
    runs = plan["schedule"]
    require(
        runs == order_for(read(source / "historical.json"), len(runs), series)
        and plan["archive"] == sha(source / "historical.json")
        and plan["reference"] == ref["digest"]
        and plan["eligible"] is False,
        "wrong diagnostic design",
    )
    verify_manifest(ref, full=True)
    for name, data in plan["builds"].items():
        if "design" in plan:
            base = out / "builds" / name / "scorer"
            admissible(base / "release", base / "check")
        require(
            sha(out / "builds" / name / "source.patch") == data["patch"]
            and git(REPO, "rev-parse", data["revision"] + "^") == plan["engine"],
            "CPU diagnostic sources changed",
        )
    segments, launches, readings = schedule_log(out, plan)
    requested = [(r["seed"], k) for r in runs for k in r["arms"]]
    sensors = resource_check(readings, [], expected=requested)
    require(
        segments[-1]["issue"] is None and len(launches) == len(requested), "incomplete CPU characterization"
    )
    observed = {(entry["seed"], entry["variant"]): entry for entry in launches}
    results = []
    for item in runs:
        seed = item["seed"]
        src = source / str(seed)
        episode = src / "episodes.csv.gz"
        actual = episodes(episode)
        require(
            policy(src / "net.mpw") == item["policy"] and actual["games"] == item["games"], "archive drift"
        )
        row = dict(
            seed=seed,
            sequence=" ".join(item["arms"]),
            score=actual["score"],
            decisions=actual["decisions"],
            policy=item["policy"],
            games=actual["games"],
        )
        for name in VARIANTS[series]:
            row[name + "_ms"] = check_arm(
                out, name, seed, source, plan["builds"][name], series, ref["root"]
            )
            require(
                row[name + "_ms"] == observed[seed, name]["ms"]
                and observed[seed, name]["games"] == item["games"],
                "recorded launch changed",
            )
        effects = contrasts(row, series)
        require(row.keys().isdisjoint(effects), "a contrast hides an observed arm")
        results.append(row | effects)
    measures = {}
    for k in results[0]:
        if k.endswith("_ms"):
            values = [r[k] for r in results]
            measures[k] = summary(values) | dict(
                positive=sum(v > 0 for v in values), median_interval=median_interval(values)
            )
    return dict(
        kind=plan["kind"],
        eligible=False,
        seeds=len(runs),
        timed=len(requested),
        plan_sha256=sha(out / "plan.json"),
        resources=sensors,
        segments=segments,
        statistics=measures,
    ), results


def check_report(out, report):
    """Require the raw clocks, current analysis and any original sealed analysis to agree."""
    from .contrast import JOINT

    out = Path(out)
    old = read(out / "analysis.json")
    if old == report:
        return True
    plan = read(out / "plan.json")
    require(
        study_name(plan) == JOINT and plan["engine"] == "e1fa68175ddf6dc5962f7d3e06dee51f6b19017b",
        "saved analysis drift",
    )
    metrics = report["statistics"].copy()
    metrics["combined_ms"] = metrics.pop("combined_saving_ms")
    require(
        old == report | dict(statistics=metrics) and report == read(out / "analysis-v2.json"),
        "joint analysis drift",
    )
    return True


def characterize(ref, source, out, *, count=8, timeout=7200, series=STANDARD):
    """Run only this preregistered, counterbalanced, CPU-only characterization."""
    require(timeout > 0, "positive time allowance")
    out = Path(out).expanduser().resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    src = Path(source).resolve()
    schedule = order_for(read(src / "historical.json"), count, series)
    frozen = verify_manifest(ref, full=True)
    engine = source_check()
    with lock(MACHINE):
        builds = build_block(out, frozen, engine, series)
        seal(
            out / "plan.json",
            dict(
                kind="CPU attribution on unchanged archived Breakout policies",
                eligible=False,
                reference=ref["digest"],
                archive=sha(src / "historical.json"),
                engine=engine,
                arms=VARIANTS[series],
                schedule=schedule,
                builds=builds,
                timeout=timeout,
                design=precommit(series, count),
            ),
        )
    return run_remaining(ref, src, out, frozen, schedule, builds, out, 0, timeout, series)


def run_remaining(ref, src, out, frozen, schedule, builds, destination, offset, timeout, series=STANDARD):
    end = time.monotonic() + timeout
    readings = []
    launches = []
    issue = None
    try:
        for index, item in enumerate(schedule):
            if (index + 1) * 4 <= offset:
                continue
            seed = item["seed"]
            policy_dir = src / str(seed)
            for place, name in enumerate(item["arms"]):
                if index * 4 + place < offset:
                    continue
                folder = out / str(seed) / name
                binary = out / "builds" / name / "scorer" / "release"
                with lock(MACHINE, wait=True) as handle:
                    wait_for_idle(out, end, readings, pausable=True)
                    require(
                        sha(binary) == builds[name]["release"]
                        and policy(policy_dir / "net.mpw") == item["policy"],
                        "policy or binary changed",
                    )
                    verify_manifest(ref)
                    folder.mkdir(parents=True, exist_ok=False)
                    with lock(MEASURING, wait=True):
                        info = score_once(
                            frozen,
                            binary,
                            policy_dir,
                            seed,
                            folder,
                            "packed",
                            handle,
                            config=VARIANTS[series][name],
                        )
                    readings.append(sample(out, 0.35, pressure=False) | dict(step=name, seed=seed))
                    require(info["games"] == item["games"], "episode drift")
                    launches.append(dict(seed=seed, variant=name, ms=info["ms"], games=info["games"]))
                    atomic(destination / "progress.json", dict(readings=readings, launches=launches))
            # Audit independently on the archived export, after all clocks in the block.
            for name in item["arms"]:
                probe = out / "builds" / name / "scorer" / "check"
                with lock(MACHINE, wait=True) as handle:
                    require(sha(probe) == builds[name]["check"], "probe drift")
                    independent(
                        frozen,
                        policy_dir,
                        seed,
                        out / str(seed) / name / "audit",
                        probe,
                        pass_fds=(handle.fileno(),),
                    )
            print("independently verified archived CPU block", seed, flush=True)
    except Exception as exc:
        issue = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        seal(destination / "resources.json", readings)
        seal(destination / "attempt.json", dict(eligible=False, issue=issue, launches=launches))
    data, rows = audit_block(ref, src, out)
    seal(out / "analysis.json", data)
    export_table(out / "effects.csv", rows)
    return data
