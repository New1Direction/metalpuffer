"""Reproducible CPU-only controls. No method in this module can create a campaign launch."""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path
from statistics import median

from .archive import audit
from .archive_metrics import collect
from .bench import independent
from .common import (
    MACHINE,
    MEASURING,
    PIN,
    REPO,
    Blocked,
    atomic,
    lock,
    read,
    require,
    run,
    seal,
    sha,
)
from .diagnostic_pause import EXPIRED, Suspended, boundary, pause_aware_wait
from .monitor import problems, sample
from .offline import replay_corpus
from .profiling import build_queue_profile, queue_profile
from .recipes import BASE, PACKED
from .report import export_table
from .statistics import summary
from .validate import OFFSET, audit_games, policy, reconcile
from .workspace import (
    build_cpu,
    build_frozen_cpu,
    source_check,
    verify_manifest,
    worktree,
)


def tables(source, replays, out):
    result, old, rows = collect(source, replays)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    export_table(out / "published.csv", old)
    if rows:
        export_table(out / "replays.csv", rows)
    atomic(out / "historical-metrics.json", result)
    return result


def run_corpus(folder, *, resume=False):
    """Rebuild the archived score-only evidence under the pinned reference."""
    folder = Path(folder).expanduser().resolve()
    with lock(folder.parent / ("." + folder.name + ".corpus.lock")):
        source = folder / "published"
        if not resume:
            folder.mkdir(mode=0o700, parents=True, exist_ok=False)
            with lock(MACHINE):
                head = source_check()
                audit(source)
                ref = worktree(folder / "frozen", PIN)
                manifest = build_frozen_cpu(ref, folder / "build")
                build_cpu(ref, folder / "packed", PACKED)
                verify_manifest(manifest, full=True)
                seal(folder / "source.json", dict(engine=head, archive=sha(source / "historical.json")))
        else:
            manifest = read(folder / "build/reference.json")
            require(
                read(folder / "source.json")
                == dict(engine=source_check(), archive=sha(source / "historical.json")),
                "different study revision or inputs",
            )
            from .quarantine import admissible

            admissible(folder / "packed/release", folder / "packed/check")
        replay_corpus(folder / "replays", manifest, folder / "packed", source, resume=resume)
        return tables(source, folder / "replays", folder / "tables")


def wait_for_idle(root, until, observations, *, pausable=False):
    """Record all attempts, including load that prevented a diagnostic."""
    clear = 0
    while time.monotonic() < until:
        if pausable:
            boundary(root)
        reading = sample(root, 0.5, pressure=False)
        issues = problems(reading, timing=True)
        observations.append(reading | dict(issues=issues))
        clear = clear + 1 if not issues else 0
        if clear >= 2:
            if pausable:
                boundary(root)
            return
        if issues:
            delay = min(5, max(0, until - time.monotonic()))
            if pausable:
                pause_aware_wait(root, delay)
            else:
                time.sleep(delay)
    if pausable:
        raise Suspended(EXPIRED)
    raise Blocked(EXPIRED)


def score_once(ref, scorer, src, seed, folder, arm, handle, *, config=None):
    """Clock the scorer through CSV compression, writing and hashing. Omit no work."""
    cfg = {"packed": PACKED, "queue": BASE}[arm]
    if config is not None:
        from .recipes import validate

        cfg = validate(config)
        require(
            arm == cfg["scorer"] and cfg["workers"] == 10,
            "diagnostic needs ten workers and matching scorer",
        )
    trial = folder / (arm + ".csv.gz")
    request = dict(
        reference=str(ref),
        trainer=str(ref),
        config=cfg,
        seed=seed,
        folder=str(trial),
        scorer_path=str(scorer) if arm == "packed" else None,
        archived_policy=str(src / "net.mpw"),
    )
    meta = folder / (arm + ".json")
    seal(meta, request)
    result = folder / (arm + "-result.json")
    run(
        [sys.executable, "-B", "-m", "tools.metalswarm.timed", meta],
        REPO,
        result,
        timeout=120,
        pass_fds=(handle.fileno(),),
    )
    data = read(result)
    actual = audit_games(trial, src / "episodes.csv.gz")
    reconcile(actual, data)
    require(
        data["seed"] == seed + OFFSET
        and data["episode_sha256"] == sha(trial)
        and 0 < data["cpu_seconds"] <= data["archive_eval_ns"] * 1e-9,
        "diagnostic clock or hash invalid",
    )
    return dict(arm=arm, ms=data["archive_eval_ns"] / 1e6, core_ms=data["cpu_seconds"] * 1e3, **actual)


def paired_scores(ref, packed, source, out, *, count=6, timeout=900, profile=True, resume=False):
    """Alternate fresh CPU processes on an unchanged archive. Keep every scheduled outcome."""
    out = Path(out).expanduser().resolve()
    with lock(out.parent / ("." + out.name + ".comparison.lock")):
        return _paired_scores(
            ref, packed, source, out, count=count, timeout=timeout, profile=profile, resume=resume
        )


def _paired_scores(ref, packed, source, out, *, count, timeout, profile, resume):
    from .score_resume import interrupt, load

    require(count in range(2, 31, 2) and timeout > 0, "even diagnostic cohort required")
    if not resume:
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
    else:
        require(out.is_dir() and not profile, "resume requires an existing --scorers-only schedule")
    source = Path(source).resolve()
    packed = Path(packed).resolve()
    frozen = verify_manifest(ref, full=True)
    scorer, probe = packed / "release", packed / "check"
    from .quarantine import admissible

    admissible(scorer, probe)
    archive = read(source / "historical.json")
    require(archive["release"] == PIN and archive["kind"] == "archive audit only", "wrong source")
    require(sorted(x["seed"] for x in archive["rows"]) == list(range(263201, 263231)), "cohort changed")
    # Fixed positions in the published table, with balanced randomized order.
    arms = ["queue", "packed"] * (count // 2)
    random.Random(7274609).shuffle(arms)
    order = [
        dict(first=arm, seed=r["seed"], policy=r["policy"], games=r["games"])
        for arm, r in zip(arms, archive["rows"][:count], strict=True)
    ]
    manifest = dict(
        kind="archive CPU only",
        eligible=False,
        order=order,
        reference=ref["digest"],
        archive=sha(source / "historical.json"),
        scorer=sha(scorer),
        probe=sha(probe),
        profile=profile,
        engine=source_check(),
        timeout_s=timeout,
    )
    paused = False
    if resume:
        saved = read(out / "plan.json")
        require(saved == manifest | dict(timeout_s=saved["timeout_s"]), "schedule, engine or build changed")
        manifest = saved
        reports, carry, readings, parent = load(out, manifest)
    else:
        seal(out / "plan.json", manifest)
        readings, reports, carry, parent = [], [], [], None
    end = time.monotonic() + timeout
    profiles = []
    issue = None
    try:
        with lock(MACHINE):
            if profile:
                build_queue_profile(frozen, out)
        for slot in order[len(reports) :]:
            seed = slot["seed"]
            src = source / str(seed)
            dest = out / str(seed)
            dest.mkdir(exist_ok=resume)
            timing, carry = carry, []
            with lock(MACHINE, wait=True) as handle:
                require(policy(src / "net.mpw") == slot["policy"], "policy drift")
                arms_in_order = (slot["first"], "queue" if slot["first"] == "packed" else "packed")
                for arm in arms_in_order[len(timing) :]:
                    try:
                        wait_for_idle(out, end, readings, pausable=not profile)
                    except Suspended as exc:
                        interrupt(out, manifest, reports, timing, readings, f"Suspended: {exc}")
                        paused = True
                        raise
                    verify_manifest(ref)
                    require(sha(scorer) == manifest["scorer"], "scorer drift")
                    with lock(MEASURING, wait=True):
                        data = score_once(frozen, scorer, src, seed, dest, arm, handle)
                    require(data["games"] == slot["games"], "wrong episodes")
                    timing.append(data)
                    readings.append(sample(out, 0.35, pressure=False) | {"step": arm, "seed": seed})
                require(sha(probe) == manifest["probe"], "probe drift")
                checks = independent(frozen, src, seed, dest / "audit", probe, pass_fds=(handle.fileno(),))
                require(checks["ordered_games"] == slot["games"], "replay parity")
                a, b = sorted(timing, key=lambda r: r["arm"], reverse=True)
                require((a["arm"], b["arm"]) == ("queue", "packed"), "arm names")
                reports.append(
                    dict(
                        seed=seed,
                        first=slot["first"],
                        decisions=a["decisions"],
                        score=a["score"],
                        queue_ms=a["ms"],
                        packed_ms=b["ms"],
                        paired_saving_ms=a["ms"] - b["ms"],
                        audit_ms=checks["audit_ms"],
                        games=a["games"],
                        policy=slot["policy"],
                    )
                )
                atomic(out / "progress.json", dict(rows=reports, resources=readings))
                print("Scorer parity on archived training seed", seed, flush=True)
        if profile:
            with lock(MACHINE):
                for slot in order[:3]:
                    wait_for_idle(out, end, readings)
                    seed = slot["seed"]
                    report = queue_profile(frozen, out, source / str(seed), seed)
                    from .archive_metrics import lane_workload

                    expected = lane_workload(source / str(seed) / "episodes.csv.gz")
                    require(
                        all(report[k] == expected[k] for k in ("active", "padded")), "padded lanes differ"
                    )
                    profiles.append(report)
        verify_manifest(ref, full=True)
    except Exception as exc:
        issue = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        ok = issue is None and len(reports) == count
        data = dict(
            complete=ok,
            issue=issue,
            eligible=False,
            scheduled=count,
            rows=reports,
            profiles=profiles,
            kind="archived CPU score only, all independent checks excluded from clocks",
        )
        if ok:
            data["summary"] = {
                k: summary([r[k] for r in reports])
                for k in ("queue_ms", "packed_ms", "paired_saving_ms", "audit_ms")
            }
            if profiles:
                data["estimates_ms"] = {
                    k: median(r["estimated_components_ms"][k] for r in profiles)
                    for k in profiles[0]["estimated_components_ms"]
                }
            export_table(out / "scores.csv", reports)
        if not paused:
            if parent:
                data["handoff"] = parent
            seal(out / "resources.json", readings)
            seal(out / "result.json", data)
    return data
