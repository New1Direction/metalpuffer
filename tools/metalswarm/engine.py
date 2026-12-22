"""One durable campaign. The watchdog owns the worker and the worker owns all local tools."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

from . import designs, research
from .bench import check_evidence, compare_plan
from .clockwork import inactive, pass_pilot, phase, readiness, start_clock
from .common import (
    MACHINE,
    PIN,
    REPO,
    Blocked,
    Invalid,
    atomic,
    canonical,
    digest,
    git,
    lock,
    read,
    require,
    seal,
    sha,
    strict_loads,
)
from .faults import drill
from .local.build import build as build_model
from .models import LocalModel, describe, files_for
from .monitor import hardware, metal_device, prevent_sleep, sample
from .profiling import stage_profile
from .recipes import BASE
from .referee import adjudicate
from .roles import PILOT, ROLES
from .statistics import paired
from .store import Journal
from .trials import (
    Interrupted,
    ablate,
    available,
    boundary,
    building,
    control,
    evaluate,
    group,
    one,
    order_for,
    rebuild_pairs,
    regression,
)
from .workspace import (
    build_cpu,
    check_release,
    freeze_reference,
    pin_engine,
    source_check,
    verify_manifest,
    verify_qualification,
    verify_release,
    worktree,
)


def set_phase(j, name):
    if j.get("phase") != name:
        with j.tx():
            j.set("phase", name)
            j.event("supervisor", "phase", dict(name=name))


def prerequisites(j):
    """No shortened or simulated mode. A blocked launch cannot arm the clock."""
    machine = hardware()
    j.set("hardware", machine)
    j.observe(sample(j.root))
    if machine["architecture"] != "arm64" or machine["chip"] != "Apple M4" or machine["cpus"] != 10:
        raise Blocked("base Apple M4 required")
    if not metal_device():
        raise Blocked("MTLCreateSystemDefaultDevice returned no Metal device")
    if not j.get("dashboard_ready"):
        raise Blocked("loopback dashboard unavailable")
    if not all(shutil.which(x) for x in ("make", "python3", "git", "clang++", "clang", "xcrun")):
        raise Blocked("Apple command line build tools required")
    head = source_check()
    require(
        not git(REPO, "status", "--porcelain", "--", "tools/metalswarm"),
        "commit the local MetalSwarm engine first",
    )
    if not j.get("engine"):
        with j.tx():
            j.set("engine", head)
            j.event("supervisor", "prerequisites", dict(revision=head, hardware=machine))
    require(j.get("engine") == head, "engine revision changed during campaign")
    pin_engine(j)
    j.set("host_ready", True)


def reference_setup(j):
    if j.get("reference"):
        ref = read(j.get("reference"))
        verify_manifest(ref, full=True)
        require(ref["mode"] == "complete" and ref["digest"] == j.get("reference_digest"), "reference drift")
        probe = Path(j.get("original_probe"))
        require(sha(probe) == j.get("probe_sha"), "reference probe drift")
        require(
            verify_release(Path(j.get("reference")).parent / "release", PIN) == j.get("release_proof"),
            "baseline qualification drift",
        )
        return ref, probe
    set_phase(j, "baseline")
    (j.root / "trees").mkdir(exist_ok=True)
    available(j, timed=True)
    folder = j.root / "baseline" / str(time.time_ns())
    folder.mkdir(parents=True)
    with lock(MACHINE):
        tree = worktree(j.root / "trees" / ("frozen-" + str(time.time_ns())), PIN)
        outcomes = check_release(tree, folder / "release", heartbeat=j.beat)
        require(all(x["passed"] for x in outcomes), "clean release reproduction failed")
        ref = freeze_reference(tree, folder)
        build_cpu(tree, folder / "probe")
        probe = folder / "probe/check"
        verify_manifest(ref, full=True)
    with j.tx():
        j.set("reference", str(folder / "reference.json"))
        j.set("original_probe", str(probe))
        j.set("probe_sha", sha(probe))
        j.set("reference_digest", ref["digest"])
        j.set("release", outcomes)
        j.set("release_proof", verify_release(folder / "release", PIN))
        j.event("referee", "release_reproduced", dict(reference=ref["digest"], revision=PIN))
    return ref, probe


def prepare_model(j, settings):
    if j.get("model"):
        manifest = read(j.get("model"))
        require(digest(manifest) == j.get("model_hash"), "model manifest changed")
        decoder = LocalModel(manifest, j.root / "inference.log")
        if settings.get("stage_experts"):
            with lock(MACHINE):
                j.log("expert_cache", decoder.stage(j.root, heartbeat=j.beat))
        return decoder
    kinds = [settings["backend"]]
    if kinds == ["auto"]:
        kinds = ["gguf"] if settings.get("model") else ["apple", "met4l"]
    errors = []
    for kind in kinds:
        location = j.root / "models" / (kind + "-" + str(time.time_ns()))
        decoder = None
        try:
            files = files_for(
                kind, settings.get("model"), settings.get("tokenizer"), settings.get("tokenizer_python")
            )
            available(j, timed=False)
            runtime = build_model(kind, location, settings.get("met4l"))
            with lock(MACHINE):
                manifest = describe(kind, runtime, files)
                seal(location / "manifest.json", manifest)
                decoder = LocalModel(manifest, j.root / "inference.log")
                if settings.get("stage_experts"):
                    j.log("expert_cache", decoder.stage(j.root, heartbeat=j.beat))
                t = time.time()
                answer = decoder.generate(
                    "Complete this Python expression. The number of groups of four in 1024 games is "
                    + (
                        "given by\n1024 // 4 == "
                        if kind == "met4l"
                        else "what? Reply with the integer only."
                    ),
                    seed=8242,
                    until=t + (900 if kind == "met4l" else 150),
                    limit=8,
                    heartbeat=j.beat,
                )
                require("256" in answer["text"], "local inference sanity check failed")
                elapsed = time.time() - t
                result = dict(**answer, elapsed=elapsed, passed=True, backend=kind, concurrency=1)
                seal(location / "probe.json", result)
            with j.tx():
                j.set("model", str(location / "manifest.json"))
                j.set("model_hash", digest(manifest))
                j.set("model_probe", result)
                j.event("supervisor", "local_model_ready", dict(name=manifest["model"], elapsed=elapsed))
            return decoder
        except (OSError, Blocked, ValueError, subprocess.SubprocessError) as exc:
            if decoder:
                decoder.dispose()
            errors.append(f"{kind}: {exc}")
            j.log("backend_failed", dict(backend=kind, error=str(exc)))
    raise Blocked("no usable local model. " + " / ".join(errors))


def leased(j, key, agent, task, function, *, priority=1):
    """One integration lane. A completed operation returns its recorded result on recovery."""
    boundary(j, search=bool(j.get("start")))
    row = j.one("SELECT * FROM jobs WHERE name=?", key)
    if row:
        require(row["agent"] == agent and row["kind"] == task, "task identity changed on recovery")
    if row and row["state"] == "done":
        return strict_loads(row["result"])
    if row and row["state"] == "failed":
        raise Invalid("failed job retained " + key)
    j.enqueue(key, agent, task, {}, priority)
    job = j.claim(ttl=600)
    if not job and j.get("requested") != "run":
        boundary(j, search=bool(j.get("start")))
        job = j.claim(ttl=600)
    if not job:
        raise Interrupted("no available lease")
    if job["name"] != key:
        # Interrupted work must be resumed by the same dispatcher and cannot change identity.
        with j.tx():
            j.db.execute("UPDATE jobs SET state='ready',lease=NULL,expires=NULL WHERE id=?", (job["id"],))
        raise Invalid("pending job requires recovery: " + job["name"])

    def heartbeat():
        j.beat()

    require(j.active_lease is None, "nested job")
    j.active_lease = job["lease"]
    try:
        result = function(heartbeat)
    except Interrupted:
        with j.tx():
            j.db.execute(
                "UPDATE jobs SET state='ready',expires=NULL,lease=NULL WHERE id=? AND state='leased' AND lease=?",
                (job["id"], job["lease"]),
            )
        raise
    except Exception as exc:
        j.settle(job["lease"], dict(error=str(exc)), failed=True)
        raise
    finally:
        j.active_lease = None
    # A model decision already acknowledged the job with the same commit that
    # recorded its experiment/credit. Other tools have their own recovery state.
    settled = j.one("SELECT state,result FROM jobs WHERE id=? AND lease=?", job["id"], job["lease"])
    require(settled, "task lease changed before return")
    if settled["state"] == "done":
        require(settled["result"] == canonical(result), "different committed decision")
    else:
        j.settle(job["lease"], result)
    return result


def pilot(j, model, ref, probe):
    if j.get("pilot_passed"):
        return
    set_phase(j, "pilot")
    j.register(pilot=True)
    if not j.get("fault_drill"):
        location = j.root / "faults" / str(time.time_ns())
        demo = Path(j.get("release")[1]["command"][3])
        outcome = drill(demo, location)
        j.set("fault_drill", outcome)
        j.set("fault_dir", str(location))
        j.log("fault_injection", outcome)
    for attempt in range(j.get("pilot_attempt", 0), 6):
        boundary(j)
        stem = f"pilot-{attempt}"
        try:
            diagnosis = leased(
                j,
                stem + "-profile",
                PILOT[1],
                "diagnose",
                lambda hb: research.analyze(j, model, PILOT[1], heartbeat=hb),
            )
            j.set("pilot_diagnosis", diagnosis)
            eid = leased(
                j,
                stem + "-patch",
                PILOT[0],
                "proposal",
                lambda hb: research.propose(j, model, PILOT[0], pilot=True, heartbeat=hb),
            )
            require(eid, "duplicate or deferred proposal")
            gate = leased(
                j,
                stem + "-integration",
                PILOT[2],
                "integration",
                lambda hb: research.integrate(j, model, eid, heartbeat=hb),
            )
            require(gate == "approved", "proposal rejected in integration")
            model.close()
            verdict = leased(
                j,
                stem + "-trial",
                PILOT[0],
                "evaluation",
                lambda hb: evaluate(j, eid, ref, probe, heartbeat=hb),
            )
            require(verdict == "review", "pilot experiment incomplete")
            interrupted = j.get("pilot_interrupt")
            require(
                interrupted
                and interrupted["generation"] < j.get("generation")
                and j.get("pilot_watchdog_exit") == 75
                and j.get("pilot_watchdog_recovered", {}).get("exit") == 76
                and j.get("pilot_watchdog_recovered")["pid"] != j.get("guardian_pid")
                and len(j.results("x" + str(interrupted["experiment"]) + "-pairs"))
                == interrupted["before"],
                "watchdog interruption not verified",
            )
            leased(
                j,
                stem + "-review",
                PILOT[3],
                "review",
                lambda hb: research.review(j, model, eid, heartbeat=hb),
            )
            pass_pilot(j, eid, j.get("fault_drill"))
            return
        except (ValueError, KeyError, TypeError) as exc:
            j.log("pilot_attempt_failed", dict(attempt=attempt, error=str(exc)))
            j.set("pilot_attempt", attempt + 1)
            model.close()
    raise Blocked("pilot did not produce a valid, independently reviewed experiment in six attempts")


def arm(j, model):
    if j.get("start"):
        return
    j.register(pilot=False)
    set_phase(j, "arming")
    j.seal_schedule()
    for agent in ROLES:
        if agent not in readiness(j, False)["missing"]:
            continue
        for attempt in range(3):
            boundary(j)
            try:
                leased(
                    j,
                    f"arm-{agent}-{attempt}",
                    agent,
                    "orientation",
                    lambda hb: research.analyze(j, model, agent, heartbeat=hb),
                )
                break
            except (Invalid, KeyError, TypeError) as exc:
                j.log("orientation_failed", dict(agent=agent, attempt=attempt, error=str(exc)))
        else:
            raise Blocked(f"{agent} could not produce an attributable independent decision")
    model.close()
    start_clock(j)
    j.checkpoint()


def action(j, model, ref, probe, task, hb):
    name, agent, eid = task["action"], task["agent"], task.get("id")
    if name == "analysis":
        return research.analyze(j, model, agent, heartbeat=hb)
    if name == "design_review":
        return research.review_design(j, model, agent, task["design_id"], heartbeat=hb)
    if name in ("proposal", "formalize"):
        return research.propose(j, model, agent, heartbeat=hb, design_id=task.get("design_id"))
    if name == "integration":
        if one(j, eid)["state"] != "proposed":
            return one(j, eid)["state"]
        return research.integrate(j, model, eid, heartbeat=hb)
    if name == "review":
        if one(j, eid)["state"] != "review":
            return one(j, eid)["state"]
        return research.review(j, model, eid, heartbeat=hb)
    model.close()
    if name == "evaluation":
        return evaluate(j, eid, ref, probe, heartbeat=hb)
    if name == "ablation":
        ablate(j, one(j, eid), ref, probe, heartbeat=hb)
        return j.get(f"ablation:{eid}")
    if name == "control":
        control(j, ref, probe, task["group"], 4, search=True)
        return task["group"]
    raise Invalid("invalid task")


def next_action(j, stage):
    # Preserve any job in progress before allocating another one.
    pending = j.get("active_task")
    if pending:
        return pending
    number = j.get("action_number", 0)
    best = research.current_best(j)
    ready = j.one("""SELECT * FROM experiments WHERE state IN ('approved','building','screening','replicating',
              'review','proposed') ORDER BY CASE state WHEN 'review' THEN 0 WHEN 'proposed' THEN 2 ELSE 1 END,
              priority DESC,id LIMIT 1""")
    if ready:
        action_name = {"review": "review", "proposed": "integration"}.get(ready["state"], "evaluation")
        agent = (
            ready["reviewer"]
            if action_name == "review"
            else ("coord-02" if ready["owner"] == "coord-01" else "coord-01")
            if action_name == "integration"
            else ready["owner"]
        )
        task = dict(action=action_name, agent=agent, id=ready["id"])
    elif stage == "controls" and time.time() - j.get("last_control", 0) >= 1200:
        task = dict(action="control", agent="startup-03", group=f"controls-{number}")
    elif stage == "integration" and best and not j.get(f"ablation:{best['id']}"):
        task = dict(action="ablation", agent=best["owner"], id=best["id"])
    elif j.get("open_designs"):
        task = designs.task(j)
    else:
        worker = research.select_agent(j)
        agent = worker["id"]
        name = "analysis" if worker["family"] == "review" or stage == "controls" else "proposal"
        task = dict(action=name, agent=agent, turn=True)
    task["key"] = f"campaign-{number}"
    j.set("active_task", task)
    return task


def research_step(j, model, ref, probe, stage):
    from .common import SCHEDULE

    if (
        j.get("completion_reserved") + SCHEDULE["model_tokens_per_decision"]
        > SCHEDULE["model_completion_budget"]
    ):
        model.close()
        inactive(j, "local inference token budget exhausted")
        time.sleep(min(30, max(0, j.get("freeze_by") - time.time())))
        return
    if time.time() - j.get("last_rank", 0) > 3600:
        research.rerank(j)
    task = next_action(j, stage)
    agent = task["agent"]
    try:
        leased(j, task["key"], agent, task["action"], lambda hb: action(j, model, ref, probe, task, hb))
        if task["action"] == "control":
            j.set("last_control", time.time())
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError, Blocked) as exc:
        model.close()
        with j.tx():
            j.event(agent, "action_failed", dict(task=task, error=str(exc)))
            j.remember(agent, "diagnosis", dict(task=task["action"], error=str(exc)))
            if task.get("design_id"):
                item = designs.fetch(j, task["design_id"])
                expected = "waiting" if task["action"] == "design_review" else "recommended"
                if item["state"] == expected:
                    designs.transition(j, item["id"], agent, "failed", reason=str(exc))
            if task.get("id"):
                j.db.execute(
                    "UPDATE experiments SET state='failed',updated=?,outcome=? WHERE id=? AND state!='accepted'",
                    (time.time(), canonical(dict(reason=str(exc))), task["id"]),
                )
        if isinstance(exc, Blocked):
            inactive(j, str(exc))
            time.sleep(2)
    with j.tx():
        if task.get("turn"):
            j.set("round_members", j.get("round_members", []) + [agent])
        j.set("action_number", j.get("action_number", 0) + 1)
        j.set("active_task", None)


def fallback(j):
    """If no change qualified, run a locked repeat of the reference, never claim a speed win."""
    row = j.one("SELECT * FROM experiments WHERE kind='control-only'")
    if row:
        return row
    now = time.time()
    with j.tx():
        eid = j.db.execute(
            """INSERT INTO experiments(created,owner,reviewer,kind,area,hypothesis,risk,
               falsifier,expected,fingerprint,config,parents,state,priority,updated)
               VALUES(?,?,?,'control-only','baseline',?,?,?,0,?,?,'[]','control',1,?)""",
            (
                now,
                "coord-01",
                "review-01",
                "No eligible challenger, unchanged reference reliability",
                "No optimization claim",
                "Any mismatch disproves reproducibility",
                digest(BASE),
                canonical(BASE),
                now,
            ),
        ).lastrowid
        j.event("supervisor", "reference_only", dict(id=eid))
    return one(j, eid)


def freeze(j, ref, probe):
    if j.get("freeze"):
        # A crash between the SQLite commit and the file rename is recoverable.
        location = j.root / "finalist.json"
        if not location.exists():
            seal(location, j.get("freeze"))
        require(read(location) == j.get("freeze"), "frozen descriptor drift")
        return
    if j.get("failed_control_release"):
        raise Blocked("unchanged control failed qualification, holdout remains sealed")
    selected = j.get("chosen")
    if selected is None:
        exp = research.current_best(j) or fallback(j)
        selected = exp["id"]
        j.set("chosen", selected)
    exp = one(j, selected)
    if exp["kind"] != "control-only":
        require(
            exp["state"] == "accepted" and exp["review"] and exp["owner"] != exp["reviewer"],
            "unreviewed finalist",
        )
    verify_manifest(ref, full=True)
    try:
        build = building(j, exp, ref, "final", integrated=True, search=False, heartbeat=j.beat)
        verify_manifest(build, full=True)
        exp = one(j, selected)
        verified = verify_qualification(build)
        shared = regression(j, exp, ref)
        require(shared["passed"], "shared regression failed")
    except (Invalid, subprocess.SubprocessError) as exc:
        # Only an unseen holdout permits discarding a broken finalist. The
        # rejected revision, old comparison and gate failure remain inspectable.
        require(
            not j.get("freeze") and not j.one("SELECT id FROM launches WHERE group_name='final'"),
            "cannot change a frozen finalist",
        )
        if exp["kind"] == "control-only":
            # There is no different eligible experiment. Retain the failed release,
            # leave the schedule sealed and never loop on a failed control gate.
            with j.tx():
                failure = dict(experiment=selected, error=str(exc), build=j.get("build:final"))
                j.set("failed_control_release", failure)
                j.event("referee", "control_release_failed", failure)
            raise Blocked("unchanged control failed qualification, holdout remains sealed") from exc
        with j.tx():
            j.db.execute(
                "UPDATE experiments SET state='disqualified',updated=? WHERE id=?", (time.time(), selected)
            )
            j.set("rejection:" + str(selected), dict(error=str(exc), build=j.get("build:final")))
            j.set("build:final", None)
            j.set("chosen", None)
            j.event("referee", "qualification_failed", dict(experiment=selected, error=str(exc)))
        return
    require(build["integrated"] and build["revision"] == exp["revision"], "freeze mismatch")
    descriptor = dict(
        experiment=selected,
        revision=exp["revision"],
        build=build["digest"],
        config=build["config"],
        scorer=sha(build["scorer"]),
        trainer=sha(Path(build["root"]) / "metalpuffer"),
        probe=sha(build["probe"]),
        patch=sha(exp["patch"]),
        reference=ref["digest"],
        commitment=j.get("commitment"),
        engine=j.get("engine"),
        contract=j.get("contract"),
        qualification=verified,
        release=j.get("release_proof"),
        regression=digest(shared),
        model=j.get("model_hash"),
        engine_sources=j.get("engine_sources"),
        at=time.time(),
        control_only=exp["kind"] == "control-only",
    )
    with j.tx():
        j.set("freeze", descriptor)
        j.event("referee", "frozen", descriptor)
    seal(j.root / "finalist.json", descriptor)


def finalize_pairs(j, ref, probe):
    freeze(j, ref, probe)
    frozen = j.get("freeze")
    exp = one(j, frozen["experiment"])
    build = read(j.get("build:final"))
    require(
        frozen["revision"] == build["revision"]
        and frozen["build"] == build["digest"]
        and frozen["config"] == build["config"]
        and frozen["reference"] == ref["digest"]
        and frozen["patch"] == sha(exp["patch"])
        and frozen["qualification"] == verify_qualification(build)
        and frozen["release"] == verify_release(Path(j.get("reference")).parent / "release", PIN),
        "finalist drift",
    )
    verify_manifest(ref, full=True)
    verify_manifest(build, full=True)
    order = j.unseal()
    plan = compare_plan(order, ref, probe, build)
    samples = group(j, "final", plan, ref, build, keep_failures=True)
    for launch, spec in zip(samples, plan, strict=True):
        if launch["state"] == "verified":
            check_evidence(launch, spec)
    stats = paired(samples, order, final=True)
    second = adjudicate(samples, order, stats)
    for name, value in (("holdout", stats), ("independent", second)):
        location = j.root / "analyses" / (name + ".json")
        if location.exists():
            require(read(location) == value, "previous " + name + " analysis changed")
        else:
            seal(location, value)
    with j.tx():
        j.set("holdout", stats)
        j.set("independent_stats", second)
        j.event(
            "referee",
            "independent_statistics",
            dict(verified=second["verified"], digest=digest(second), reason=second.get("reason")),
        )
    launches = rebuild_pairs(j, exp, ref, probe)
    j.set("cold", launches)
    shared = regression(j, exp, ref)
    verify_manifest(ref, full=True)
    verify_manifest(build, full=True)
    require(digest(shared) == frozen["regression"], "qualification record changed")
    if (
        second["verified"]
        and stats["complete"]
        and len(launches) == 10
        and all(r["passed"] for r in launches)
    ):
        from .report import recheck_final

        require(recheck_final(j), "independent recheck did not pass")
        j.set("evidence_rechecked", True)
    with j.tx():
        j.set(
            "final_complete",
            dict(
                at=time.time(),
                regression=shared,
                eligible=bool(
                    stats["passed"]
                    and second["verified"]
                    and not frozen["control_only"]
                    and len(launches) == 10
                    and all(r["passed"] for r in launches)
                ),
            ),
        )
        j.event(
            "referee",
            "final_analysis",
            dict(
                complete=stats["complete"],
                quality=stats["quality"],
                speed=stats["speed"],
                separate_rebuilds=len(launches),
            ),
        )


def replication(j, ref, probe):
    # Replication data are permanently separate. No model is invoked after freeze.
    remaining = j.get("deadline") - time.time()
    cost = j.get("pilot_passed")["max_cost_s"]
    if remaining < max(120, 8 * cost + 40):
        j.beat()
        time.sleep(max(0, min(10, remaining)))
        return
    build = read(j.get("build:final"))
    verify_manifest(build, full=True)
    ix = j.get("replications", 0)
    label = f"replicate-{ix}"
    order = order_for(j, label, 2)
    rows = group(j, label, compare_plan(order, ref, probe, build), ref, build, keep_failures=True)
    report = paired(rows, order)
    atomic(j.root / "analyses" / (label + ".json"), report)
    j.set("replications", ix + 1)
    j.log("replication", dict(group=label, complete=report["complete"], exact=report.get("exact")))


def finish(j, why):
    with j.tx():
        if j.get("finished"):
            return
        now = time.time()
        for row in j.rows("SELECT id FROM launches WHERE state='planned'"):
            j.db.execute(
                "UPDATE launches SET state='missing',finished=?,error=? WHERE id=?", (now, why, row["id"])
            )
        j.set("finished", dict(at=now, reason=why))
        j.set("phase", "finished")
        j.event("supervisor", "finished", dict(reason=why))
    j.checkpoint()


def worker(root):
    with Journal(root) as j, lock(j.root / "worker.lock"), prevent_sleep():
        require(
            j.get("guardian_pid") == os.getppid() and j.get("dashboard_ready"),
            "managed supervisor required",
        )
        j.owner_pid = os.getppid()
        with lock(MACHINE, wait=True):
            j.chain()
            j.recover()
        with j.tx():
            j.set("generation", j.get("generation", 0) + 1)
            j.set("worker_pid", os.getpid())
            j.set("managed", True)
            j.event("supervisor", "worker_started", dict(generation=j.get("generation")))
        model = None
        try:
            if j.get("finished"):
                return
            boundary(j)
            prerequisites(j)
            ref, probe = reference_setup(j)
            if not j.get("initial_baseline"):
                control(j, ref, probe, "fresh-baseline", 30)
            from .prior import install_lessons

            install_lessons(j)
            if not j.get("profile_summary"):
                stage_profile(j, Path(ref["root"]), j.results("fresh-baseline"))
            if not j.get("freeze") and phase(j) != "freeze":
                model = prepare_model(j, read(j.root / "settings.json"))
                pilot(j, model, ref, probe)
                arm(j, model)
            while True:
                boundary(j)
                which = phase(j)
                set_phase(j, which)
                if which in ("controls", "search", "integration"):
                    try:
                        research_step(j, model, ref, probe, which)
                    except Interrupted as exc:
                        if str(exc) != "validation reserve":
                            raise
                        if model:
                            model.close()
                elif which == "freeze":
                    if model:
                        model.dispose()
                    freeze(j, ref, probe)
                elif which == "holdout":
                    finalize_pairs(j, ref, probe)
                elif which == "replication":
                    replication(j, ref, probe)
                else:
                    raise Interrupted(which)
                j.checkpoint()
        except Interrupted as exc:
            if j.get("requested") == "stop" or time.time() >= j.get("deadline", float("inf")):
                finish(j, str(exc))
            else:
                raise
        finally:
            if model:
                model.dispose()
