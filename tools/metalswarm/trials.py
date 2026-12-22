"""Gated experiments. The development stream never has access to final seeds."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from random import Random
from statistics import median

from .bench import (
    attribution,
    check_evidence,
    compare_plan,
    factorial,
    make_spec,
    measure,
)
from .capacity import arrive, reassess
from .clockwork import active, inactive
from .common import (
    BUILDER,
    MACHINE,
    PIN,
    REPO,
    Blocked,
    Invalid,
    atomic,
    canonical,
    digest,
    git,
    inventory,
    lock,
    read,
    require,
    run,
    sha,
    strict_loads,
)
from .monitor import quiet
from .recipes import BASE, modifications, validate
from .statistics import paired, stage_budgets
from .workspace import build_candidate, candidate, discard_tree, verify_manifest


class Interrupted(RuntimeError):
    """A safe boundary was reached. The journal retains unfinished slots."""


def deadline(j, *, search=False):
    return j.get("freeze_by" if search else "deadline")


def boundary(j, *, search=False, margin=0):
    # Read the requested state exactly once per iteration. In particular, a
    # transition from pause directly to stop is never a resume.
    while True:
        request = j.get("requested")
        if request == "stop":
            raise Interrupted("stop")
        if request != "pause":
            require(request == "run", "unrecognized operator state")
            break
        inactive(j, "operator pause")
        if j.get("deadline", float("inf")) <= time.time():
            raise Interrupted("deadline while paused")
        time.sleep(1)
    end = deadline(j, search=search)
    if end and time.time() + margin >= end:
        raise Interrupted("validation reserve" if search else "deadline")
    active(j)


def available(j, *, timed, search=False, heartbeat=None):
    """No launch is reserved before prerequisites pass. Do not discard slow trials."""
    while True:
        boundary(j, search=search)
        try:
            quiet(j.root, timing=timed, observe=j.observe)
            return
        except Blocked as exc:
            inactive(j, str(exc))
            if heartbeat:
                heartbeat()
            time.sleep(3)


def group(j, name, specs, reference, build=None, *, search=False, heartbeat=None, keep_failures=False):
    j.plan(name, specs)
    for row in j.rows("SELECT * FROM launches WHERE group_name=? ORDER BY position", name):
        if row["state"] != "planned":
            if row["state"] != "verified" and not keep_failures:
                raise Invalid(f"earlier failure retained in {name}")
            continue
        arrive(j, row["id"])
        while True:
            boundary(j, search=search)
            if heartbeat:
                heartbeat()
            try:
                selected = build.get(row["revision"]) if build and "revision" not in build else build
                measure(j, row, reference, selected)
                break
            except Exception as exc:
                state = j.one("SELECT state FROM launches WHERE id=?", row["id"])["state"]
                if isinstance(exc, Blocked) and state == "planned":
                    inactive(j, str(exc))
                    time.sleep(3)
                    continue
                if state == "planned":
                    if not keep_failures:
                        raise
                    with j.tx():
                        j.db.execute(
                            "UPDATE launches SET state='missing',error=?,finished=? WHERE id=?",
                            (str(exc), time.time(), row["id"]),
                        )
                        j.event("referee", "invalid_before_launch", dict(id=row["id"], error=str(exc)))
                if not keep_failures:
                    raise
                break
        j.beat()
        if search:
            reassess(j)
        j.checkpoint()
    return j.results(name)


def control(j, reference, probe, name, n, *, search=False):
    specs = [make_spec(seed, "baseline", reference, probe) for seed in j.allocate(n, name)]
    rows = group(j, name, specs, reference, search=search)
    require(
        len(rows) == n and all(r["state"] == "verified" and check_evidence(r) for r in rows),
        "incomplete independent baseline",
    )
    stages = stage_budgets(rows)
    summary = dict(
        group=name,
        stages=stages,
        successes=sum(r["score"] >= 700 for r in rows),
        count=n,
        revision=PIN,
        complete=True,
    )
    with j.tx():
        j.set("bottlenecks", stages)
        j.set("controls:" + name, summary)
        j.event("referee", "baseline_measured", summary)
        if name == "fresh-baseline":
            j.set("initial_baseline", summary)
    return rows


def order_for(j, name, n):
    require(n > 0 and not n % 2, "balanced comparison")
    seeds = j.allocate(n, name)
    first = ["baseline", "candidate"] * (n // 2)
    Random(seeds[0] ^ 0x423).shuffle(first)
    return [dict(seed=seed, first=arm) for seed, arm in zip(seeds, first)]


def state(j, eid, value, **info):
    with j.tx():
        if info:
            j.db.execute(
                "UPDATE experiments SET state=?,updated=?,outcome=? WHERE id=?",
                (value, time.time(), canonical(info), eid),
            )
        else:
            j.db.execute("UPDATE experiments SET state=?,updated=? WHERE id=?", (value, time.time(), eid))
        j.event("referee", "experiment_" + value, dict(id=eid, **info))


def one(j, eid):
    result = j.one("SELECT * FROM experiments WHERE id=?", eid)
    require(result is not None, "unknown experiment")
    return result


def building(j, exp, reference, label, *, integrated=False, search=True, heartbeat=None):
    """A failed build can never stand in for a different revision or a measured arm."""
    key = "build:" + label
    old = j.get(key)
    if old:
        manifest = read(old)
        require(manifest["revision"] == exp["revision"], "resumption revision mismatch")
        verify_manifest(manifest, full=True)
        return manifest
    boundary(j, search=search)
    available(j, timed=integrated, search=search, heartbeat=heartbeat)
    directory = j.root / "builds" / label / str(time.time_ns())
    with lock(MACHINE):
        tree, revision = candidate(j, exp, clean=bool(exp.get("revision")))
        try:
            build = build_candidate(
                tree,
                directory,
                Path(reference["root"]),
                strict_loads(exp["config"]),
                integrated=integrated,
                deadline=deadline(j, search=search),
                heartbeat=heartbeat,
            )
            verify_manifest(build, full=True)
            if build["config"]["scorer"] == "packed" and j.get("disqualified:" + sha(build["scorer"])):
                raise Invalid("scorer was previously disqualified")
        except BaseException:
            if (tree / ".git").exists() and not git(tree, "status", "--porcelain"):
                discard_tree(j.root, tree)
            raise
    with j.tx():
        j.set(key, str(directory / "build.json"))
        j.event(
            exp["owner"],
            "rebuilt" if exp.get("revision") else "built",
            dict(label=label, revision=revision, digest=build["digest"], integrated=integrated),
        )
    return build


def retire(j, build):
    if build and Path(build["root"]).exists():
        discard_tree(j.root, Path(build["root"]))


def paired_development(j, reference, probe, build, label, n, *, heartbeat=None):
    order = order_for(j, label, n)
    rows = group(
        j,
        label,
        compare_plan(order, reference, probe, build),
        reference,
        build,
        search=True,
        heartbeat=heartbeat,
    )
    for row in rows:
        check_evidence(row)
    result = paired(rows, order)
    require(result["complete"], "failed development pair")
    return result, rows


def impact(result):
    return dict(
        saving_ms=result["bootstrap"]["median_saving_ms"],
        lower95_saving_ms=result["bootstrap"]["lower95_saving_ms"],
        quality=result["quality"],
        exact=result["exact"],
        successes=result["candidate"]["successes"],
        paired_seeds=result["pairs"],
        median_ms=result["candidate"]["latency_ms"]["median"],
        mean_score=result["candidate"]["points"]["mean"],
        label=result["quality_label"],
    )


def evaluate(j, eid, reference, probe, *, heartbeat=None):
    """A clean rebuild must reproduce the same policies and ordered games before review."""
    exp = one(j, eid)
    if exp["state"] in ("review", "rejected", "accepted", "inconclusive", "failed"):
        return exp["state"]
    require(exp["state"] in ("approved", "building", "screening", "replicating"), "not authorized to test")
    label = f"x{eid}"
    pilot = exp["kind"] == "pilot"
    primary = repeat = None
    try:
        state(j, eid, "building")
        primary = building(j, one(j, eid), reference, label, heartbeat=heartbeat)
        state(j, eid, "screening")
        cross = j.allocate(4 if pilot else 2, label + "-cross")
        specs = factorial(cross, reference, probe, primary)
        rows = group(j, label + "-cross", specs, reference, primary, search=True, heartbeat=heartbeat)
        for row in rows:
            check_evidence(row)
        per_seed = attribution(rows)
        original = [r for r in rows if r["arm"] == "CC"]
        b = [r for r in rows if r["arm"] == "BB"]
        first_delta = median(r["wall_ms"] - q["wall_ms"] for r, q in zip(b, original))
        screen = first_delta > 0 and min(r["score"] for r in original) >= 700
        if not pilot and not screen:
            reason = (
                "at least one weak policy"
                if min(r["score"] for r in original) < 700
                else "no paired saving"
            )
            state(
                j,
                eid,
                "rejected",
                saving_ms=first_delta,
                reason=reason,
                quality=False,
                crossed=True,
                attribution=per_seed,
                audit=True,
                reproduced=False,
                passed=False,
            )
            with j.tx():
                j.remember(
                    exp["owner"], "failed screen", dict(id=eid, reason=reason, saving_ms=first_delta)
                )
            return "rejected"
        # Cheap pilot can reject the hypothesis, but a positive result always needs fresh pairs.
        result, paired_rows = paired_development(
            j, reference, probe, primary, label + "-pairs", 10, heartbeat=heartbeat
        )
        if pilot and j.get("managed") and not j.get("pilot_interrupt"):
            with j.tx():
                j.set(
                    "pilot_interrupt",
                    dict(
                        generation=j.get("generation"),
                        experiment=eid,
                        before=len(j.results(label + "-pairs")),
                    ),
                )
                j.event("supervisor", "pilot_interruption_requested", dict(experiment=eid))
            # The parent watchdog must observe an ungraceful process exit, restart this
            # worker, recover the existing trials and perform the independent rebuild.
            __import__("os")._exit(75)
        state(j, eid, "replicating")
        repeat = building(j, one(j, eid), reference, label + "-replica", heartbeat=heartbeat)
        require(
            repeat["revision"] == primary["revision"] and repeat["root"] != primary["root"],
            "independent rebuild failed",
        )
        again = [
            make_spec(s, "candidate", reference, probe, repeat, trainer=True, scorer=True) for s in cross
        ]
        fresh = group(j, label + "-repeat", again, reference, repeat, search=True, heartbeat=heartbeat)
        for a, b in zip(original, fresh, strict=True):
            require(
                check_evidence(b) and all(a[k] == b[k] for k in ("seed", "policy", "games", "score")),
                "clean rebuild not reproducible",
            )
        outcome = impact(result) | dict(
            audit=True,
            crossed=True,
            reproduced=True,
            attribution=per_seed,
            passed=bool(result["quality"] and result["bootstrap"]["lower95_saving_ms"] > 0),
            reviewer=exp["reviewer"],
            summary=label + "-pairs",
        )
        atomic(j.root / "analyses" / (label + ".json"), dict(development=result, attribution=per_seed))
        state(j, eid, "review", **outcome)
        return "review"
    except (Invalid, OSError, subprocess.SubprocessError, ValueError) as exc:
        state(j, eid, "failed", reason=str(exc), passed=False)
        with j.tx():
            j.remember(exp["owner"], "failure", dict(id=eid, reason=str(exc)))
        if pilot:
            raise
        return "failed"
    finally:
        if one(j, eid)["state"] in ("rejected", "review", "failed"):
            retire(j, primary)
            retire(j, repeat)


def reduced_configs(j, exp):
    """Enumerate distinct single reversions plus each parent of a combined patch."""
    cfg = strict_loads(exp["config"])
    variants = {}
    if exp["kind"] != "ablation":
        for p in strict_loads(exp["parents"]):
            variants["parent-" + str(p)] = strict_loads(one(j, p)["config"])
    for k in modifications(cfg):
        changes = cfg | {k: BASE[k]}
        try:
            validate(changes)
        except Invalid:
            continue
        variants["without-" + k] = changes
    if not variants:
        variants["baseline"] = BASE
    unique = {}
    for label, data in variants.items():
        if data != cfg:
            unique.setdefault(digest(data), (label, data))
    return list(unique.values())


def queue_ablation(j, exp, label, variant):
    """Every new executable patch first goes through the normal integration queue."""
    with j.tx():
        existing = j.one("SELECT * FROM experiments WHERE fingerprint=?", digest(variant))
        if existing:
            return existing
        now = time.time()
        new = j.db.execute(
            """INSERT INTO experiments(created,owner,reviewer,kind,area,hypothesis,risk,
            falsifier,expected,fingerprint,config,parents,state,priority,updated)
            VALUES(?,?,?,'ablation',?,?,?,?,?,?,?,?,'proposed',1,?)""",
            (
                now,
                exp["owner"],
                exp["reviewer"],
                exp["area"],
                f"{label} from experiment {exp['id']}",
                exp["risk"],
                exp["falsifier"],
                exp["expected"],
                digest(variant),
                canonical(variant),
                canonical([exp["id"]]),
                now,
            ),
        ).lastrowid
        j.event("supervisor", "ablation_proposed", dict(id=new, source=exp["id"], label=label))
    return one(j, new)


def ablation_specs(order, reference, probe, main, reduced):
    from .store import expand

    result = []
    for seed, arm in expand(order):
        use = main if arm == "candidate" else reduced
        result.append(make_spec(seed, arm, reference, probe, use, trainer=bool(use), scorer=bool(use)))
    return result


def ablate(j, exp, reference, probe, *, heartbeat=None):
    """Re-measure the effect of removing each operation on fresh, matched seeds.

    Earlier measurements choose which revisions are safe to test. They cannot substitute
    for the new comparison. These exploratory comparisons never promote a patch.
    """
    eid = exp["id"]
    require(exp["state"] == "accepted", "ablation requires an independently reviewed winner")
    work = []
    pending = []
    for label, variant in reduced_configs(j, exp):
        reduced = None if variant == BASE else queue_ablation(j, exp, label, variant)
        if reduced and reduced["state"] not in ("rejected", "failed", "accepted", "inconclusive"):
            pending.append(reduced["id"])
        work.append((label, reduced))
    if pending:
        j.log("ablation_awaiting_integration", dict(source=eid, pending=pending))
        return
    outcome = {}
    for label, reduced in work:
        group_name = f"ablate-{eid}-{label}"
        if j.get("analysis:" + group_name):
            outcome[label] = j.get("analysis:" + group_name)
            continue
        if reduced and (reduced["state"] == "failed" or not reduced.get("revision")):
            outcome[label] = dict(
                experiment=reduced["id"], state="unavailable", reason="no qualified revision"
            )
            continue
        full = partial = None
        try:
            full = building(j, exp, reference, group_name + "-full", heartbeat=heartbeat)
            if reduced:
                partial = building(j, reduced, reference, group_name + "-reduced", heartbeat=heartbeat)
            order = order_for(j, group_name, 6)
            specs = ablation_specs(order, reference, probe, full, partial)
            builds = {b["revision"]: b for b in (full, partial) if b}
            rows = group(j, group_name, specs, reference, builds, search=True, heartbeat=heartbeat)
            for row, spec in zip(rows, specs, strict=True):
                check_evidence(row, spec)
            result = paired(rows, order)
            require(result["complete"], "ablation incomplete")
            data = impact(result) | dict(
                experiment=reduced["id"] if reduced else None,
                state="measured",
                group=group_name,
                main=full["revision"],
                reduced=partial["revision"] if partial else PIN,
            )
            atomic(
                j.root / "analyses" / (group_name + ".json"),
                dict(experiment=eid, comparison=data, results=result),
            )
        except (Invalid, OSError, subprocess.SubprocessError) as exc:
            data = dict(state="failed", group=group_name, reason=str(exc))
        with j.tx():
            j.set("analysis:" + group_name, data)
            j.event("referee", "ablation", dict(source=eid, label=label, outcome=data))
        retire(j, full)
        retire(j, partial)
        outcome[label] = data
    j.set(f"ablation:{eid}", outcome)


def rebuild_pairs(j, exp, reference, probe):
    """Exactly ten independently built first launches, with their adjacent second launches."""
    outputs = []
    for i, seed in enumerate(j.allocate(10, "first-second")):
        label = f"cold-{i:02}"
        done = j.get("cold_result:" + label)
        if done:
            outputs.append(done)
            continue
        build = building(j, exp, reference, label, search=False)
        specs = [
            make_spec(seed, arm, reference, probe, build, trainer=True, scorer=True)
            for arm in ("first", "second")
        ]
        samples = group(j, label, specs, reference, build, keep_failures=True)
        valid = all(r["state"] == "verified" and check_evidence(r) for r in samples)
        valid = valid and all(samples[0][k] == samples[1][k] for k in ("score", "policy", "games"))
        result = dict(
            seed=seed,
            first=samples[0].get("wall_ms"),
            second=samples[1].get("wall_ms"),
            passed=valid,
            revision=exp["revision"],
            build=build["digest"],
            group=label,
        )
        j.set("cold_result:" + label, result)
        outputs.append(result)
        retire(j, build)
    return outputs


def touched_shared_sources(exp):
    return git(
        REPO,
        "diff",
        "--name-only",
        PIN,
        exp["revision"],
        "--",
        "src",
        "shaders",
        "envs",
        "runtime",
        "Makefile",
    ).splitlines()


def verify_regression(j, exp):
    revision = exp["revision"]
    result = j.get("regression:" + revision)
    changed = touched_shared_sources(exp)
    require(
        result and result["passed"] is True and result["shared_changes"] == changed,
        "shared regression scope drift",
    )
    if changed:
        out = j.root / "regression" / revision
        require(
            sha(out.with_suffix(".log")) == result["log"]
            and sha(out / "summary.json") == result["summary"]
            and inventory(out / "evidence") == result["files"]
            and bool(result["files"]),
            "shared regression files changed",
        )
        reports = read(out / "summary.json")
        require(
            reports == result["results"]
            and set(reports) == {"A", "B"}
            and all(
                r["pass_return"] is True
                and r["pass_sps"] is True
                and r["sps"]["after"] >= 0.98 * r["sps"]["before"]
                and r["logged_return"]["after"] >= r["logged_return"]["before"]
                for r in reports.values()
            ),
            "shared regression failed",
        )
    return result


def regression(j, exp, reference):
    """Run the unchanged benchmark's shared-trainer control for a touched trainer."""
    key = "regression:" + exp["revision"]
    if j.get(key):
        return verify_regression(j, exp)
    changed = touched_shared_sources(exp)
    if not changed:
        result = dict(
            passed=True,
            shared_changes=[],
            basis="identical shared sources and flags, integrated native and release tests",
        )
    else:
        out = j.root / "regression" / exp["revision"]
        log = out.with_suffix(".log")
        require(not log.exists(), "interrupted shared regression retained")
        available(j, timed=True)
        with lock(MACHINE) as m, lock(BUILDER, wait=True) as h:
            run(
                [
                    sys.executable,
                    "-m",
                    "tools.metalswarm.regression",
                    reference["root"],
                    exp["revision"],
                    out,
                    j.get("deadline"),
                ],
                REPO,
                log,
                deadline=j.get("deadline"),
                timeout=7200,
                heartbeat=j.beat,
                pass_fds=(m.fileno(), h.fileno()),
            )
        result = dict(
            passed=True,
            shared_changes=changed,
            results=read(out / "summary.json"),
            files=inventory(out / "evidence"),
            log=sha(log),
            summary=sha(out / "summary.json"),
        )
    j.set(key, result)
    return verify_regression(j, exp)
