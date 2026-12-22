"""Evidence-based views, exports and fail-closed acceptance status."""

from __future__ import annotations

import csv
import io
import statistics
import time
from pathlib import Path

from .activity import FIELDS, credited_work, verify_roles
from .clockwork import campaign_participation, coverage, phase, readiness
from .common import (
    HERE,
    PIN,
    REPO,
    atomic,
    canonical,
    git,
    inventory,
    read,
    require,
    sha,
    strict_loads,
)
from .designs import all_designs
from .referee import adjudicate
from .research import concise, current_best
from .statistics import paired


def stale(j):
    expected = j.get("engine")
    if not expected:
        return False
    try:
        return expected != git(REPO, "rev-parse", "HEAD") or bool(
            git(
                REPO,
                "status",
                "--porcelain",
                "--",
                "tools/metalswarm",
                "src",
                "examples",
                "shaders",
                "runtime",
                "envs",
                "bench/learning",
                "bench/head_to_head",
                "bench/cross-platform",
                "Makefile",
            )
        )
    except Exception:
        return True


def gates(j):
    pilot = j.get("pilot_passed")
    credit_ok = not j.get("activity_error")
    live = readiness(j, False)
    elapsed = coverage(j)
    participation = campaign_participation(j)
    conclusion = j.get("final_complete")
    hold = j.get("holdout", {})
    cold = j.get("cold", [])
    frozen = j.get("freeze", {})
    complete = bool(hold.get("complete") and hold.get("final") and hold.get("pairs") == 100)
    parity = bool(
        conclusion
        and complete
        and not j.get("stale")
        and j.get("release")
        and frozen
        and j.get("evidence_rechecked")
        and j.get("independent_stats", {}).get("verified") is True
        and conclusion["regression"]["passed"]
    )
    reproducible = bool(parity and len(cold) == 10 and all(x["passed"] for x in cold))
    ok = bool(
        reproducible
        and not j.get("stale")
        and credit_ok
        and not frozen.get("control_only")
        and hold.get("speed")
        and hold.get("quality")
        and conclusion["eligible"]
    )
    return {
        "Four-agent pilot": bool(pilot and credit_ok),
        "32 local agents": bool(
            credit_ok and j.get("start") and not live["missing"] and participation["total"] == 32
        ),
        "Full 24-hour campaign": elapsed["full"] and credit_ok,
        "Environment parity": parity,
        "Numerical correctness": parity,
        "Learning quality": bool(complete and hold.get("quality") and parity),
        "Verified below 500 ms": ok,
        "Reproducibility": reproducible,
    }


def truth(j):
    current = time.time()
    book = coverage(j, current)
    result = gates(j)
    blocking = j.get("activity_error") or j.get("blocker")
    status = phase(j)
    stale_result = j.get("stale", False)
    if j.get("finished"):
        state = "finished"
    elif j.get("requested") == "stop":
        state = "stopping"
    elif j.get("requested") == "pause":
        state = "paused"
    elif blocking:
        state = "blocked"
    elif current - j.get("heartbeat", 0) > 90:
        state = "offline"
    elif book["start"] and j.get("pilot_passed") and readiness(j, False)["credited"] == 32:
        state = "running"
    else:
        state = "preparing"
    return dict(
        phase=status,
        state=state,
        coverage=book,
        gates=result,
        now=current,
        latest=j.get("heartbeat"),
        reason=blocking,
        finished=j.get("finished"),
        stale=stale_result,
        engine=j.get("engine"),
        revision=j.get("freeze", {}).get("revision"),
        reference=PIN,
        pilot=j.get("pilot_passed"),
        capacity=j.get("capacity"),
        agents=readiness(j, False),
        host=j.get("hardware", {}),
        url=j.get("url") if j.get("dashboard_ready") else None,
        commitment=j.get("commitment"),
        holdout=j.get("holdout"),
        referee=j.get("independent_stats"),
        cold=j.get("cold"),
        controls=j.get("initial_baseline"),
        diagnostics=j.get("diagnostics", {}),
        profile=j.get("profile_summary"),
        phase_name=status,
        participation=campaign_participation(j),
    )


def snapshot(j):
    view = truth(j)
    best = current_best(j)
    if best:
        view["best"] = concise(best) | {
            "revision": best["revision"],
            "measurement": strict_loads(best["outcome"]),
        }
    view["experiments"] = [
        concise(r)
        | dict(
            review=strict_loads(r["review"]) if r["review"] else None,
            reviewer=r["reviewer"],
            parents=strict_loads(r["parents"]),
            revision=r["revision"],
            expected=r["expected"],
            command=r["command"],
            updated=r["updated"],
        )
        for r in j.rows("SELECT * FROM experiments ORDER BY updated DESC LIMIT 60")
    ]
    view["designs"] = all_designs(j, limit=30)
    view["counts"] = {
        r["state"]: r["n"] for r in j.rows("SELECT state,COUNT(*) n FROM experiments GROUP BY state")
    }
    view["timing"] = bool(j.one("SELECT id FROM launches WHERE state='running' LIMIT 1"))
    view["pending"] = j.rows(
        "SELECT name,kind,agent,state,attempts,heartbeat FROM jobs WHERE state IN ('leased','ready') ORDER BY priority DESC,id LIMIT 6"
    )
    view["ablations"] = [
        {"group": r["key"][9:], "measurement": strict_loads(r["value"])}
        for r in j.rows(
            "SELECT key,value FROM meta WHERE key LIKE 'analysis:ablate-%' ORDER BY rowid DESC LIMIT 20"
        )
    ]
    view["workers"] = (
        j.rows("""SELECT id,family,brief,protected,phase,last_seen,last_action,calls,decisions,
        contributions,evidence,priority,failures,(SELECT hypothesis FROM experiments e WHERE e.owner=a.id
        ORDER BY updated DESC LIMIT 1) AS hypothesis FROM agents a ORDER BY id""")
    )
    for worker in view["workers"]:
        contribution = j.one(
            "SELECT topic,detail,at FROM memory WHERE agent=? ORDER BY id DESC LIMIT 1", worker["id"]
        )
        if contribution:
            value = strict_loads(contribution["detail"])
            worker["recent"] = dict(topic=contribution["topic"], at=contribution["at"], detail=value)
            if not worker["hypothesis"]:
                worker["hypothesis"] = value.get("hypothesis")
    view["memory"] = [
        dict(agent=x["agent"], at=x["at"], topic=x["topic"], detail=strict_loads(x["detail"]))
        for x in j.rows("SELECT * FROM memory WHERE shared=1 ORDER BY id DESC LIMIT 20")
    ]
    view["events"] = [
        dict(at=x["at"], actor=x["actor"], kind=x["kind"], seq=x["seq"], detail=x["detail"][:500])
        for x in j.rows("SELECT * FROM events ORDER BY seq DESC LIMIT 30")
    ]
    view["readings"] = [
        strict_loads(r["detail"])
        for r in reversed(j.rows("SELECT detail FROM resources ORDER BY id DESC LIMIT 30"))
    ]
    view["launches"] = {
        r["state"]: r["n"] for r in j.rows("SELECT state,COUNT(*) n FROM launches GROUP BY state")
    }
    view["final_count"] = j.one(
        "SELECT COUNT(*) n FROM launches WHERE group_name='final' AND state='verified'"
    )["n"]
    # No seed IDs are exposed to workers or included in the dashboard payload.
    view["series"] = []
    for item in reversed(
        j.rows("""SELECT group_name,arm,finished,evidence FROM launches
                WHERE state='verified' AND arm IN ('candidate','baseline','CC','BB')
                ORDER BY id DESC LIMIT 180""")
    ):
        ev = strict_loads(item["evidence"])
        view["series"].append(
            {k: item[k] for k in ("group_name", "arm", "finished")}
            | {k: ev[k] for k in ("wall_ms", "score", "eval_ms", "exit_ms")}
        )
    model = j.one("""SELECT COUNT(*) calls, SUM(CASE WHEN state='running' THEN 1 ELSE 0 END) active,
       SUM(CASE WHEN state='used' THEN 1 ELSE 0 END) decisions,
       SUM(CASE WHEN state IN ('failed','interrupted','invalid') THEN 1 ELSE 0 END) failures,
       SUM(output_tokens) tokens,SUM(elapsed) seconds,SUM(input_tokens) inputs FROM inference""")
    model["name"] = j.get("model_probe", {}).get("backend")
    if j.get("model") and Path(j.get("model")).is_file():
        model["name"] = read(j.get("model"))["model"]
    view["inference"] = model
    view["budgets"] = j.get("current_budgets", j.get("bottlenecks", {}))
    view["budget_source"] = "Reviewed candidate" if j.get("current_budgets") and best else "Fresh control"
    view["model_budget"] = dict(
        used=j.get("completion_reserved", 0),
        limit=read(j.root / "contract.json")["schedule"]["model_completion_budget"],
    )
    view["journal"] = j.one("SELECT seq,hash FROM events ORDER BY seq DESC LIMIT 1") or {}
    return view


def render(data, *, token=None):
    template = (HERE / "dashboard.html").read_text()
    payload = (
        canonical(dict(view=data, csrf=token))
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )
    return template.replace("__METALSWARM_STATE__", payload).encode()


def sheet_value(value):
    if isinstance(value, (list, dict)):
        value = canonical(value)
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + value
    return "" if value is None else value


def export_table(file, rows, columns=None):
    buf = io.StringIO()
    cols = columns or list(dict.fromkeys(k for r in rows for k in r))
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    for row in rows:
        w.writerow({key: sheet_value(value) for key, value in row.items()})
    atomic(file, buf.getvalue().encode())


def recheck_final(j):
    from .bench import check_evidence, compare_plan
    from .workspace import verify_manifest, verify_qualification, verify_release

    if not j.get("freeze"):
        return False
    from .common import digest
    from .faults import verify_pilot_drill
    from .trials import verify_regression
    from .workspace import verify_engine

    verify_engine(j)
    verify_roles(j)
    verify_pilot_drill(j)
    freeze = j.get("freeze")
    require(freeze["engine_sources"] == j.get("engine_sources"), "frozen engine drift")
    manifest = read(j.get("build:final"))
    reference = read(j.get("reference"))
    verify_manifest(reference, full=True)
    verify_manifest(manifest, full=True)
    require(
        freeze["build"] == manifest["digest"]
        and freeze["revision"] == manifest["revision"]
        and freeze["config"] == manifest["config"]
        and freeze["reference"] == reference["digest"]
        and freeze == read(j.root / "finalist.json"),
        "frozen manifest changed",
    )
    require(
        freeze["qualification"] == verify_qualification(manifest)
        and freeze["release"]
        == j.get("release_proof")
        == verify_release(Path(j.get("reference")).parent / "release", PIN),
        "release gate evidence changed",
    )
    require(
        freeze["contract"] == j.get("contract")
        and freeze["engine"] == j.get("engine")
        and freeze["commitment"] == j.get("commitment")
        and freeze["trainer"] == sha(Path(manifest["root"]) / "metalpuffer")
        and freeze["scorer"] == sha(manifest["scorer"])
        and freeze["probe"] == sha(manifest["probe"]),
        "changed frozen binaries or reference",
    )
    finalist = j.one("SELECT * FROM experiments WHERE id=?", freeze["experiment"])
    require(
        finalist
        and finalist["revision"] == freeze["revision"]
        and sha(finalist["patch"]) == freeze["patch"]
        and finalist["owner"] != finalist["reviewer"],
        "changed candidate patch or roles",
    )
    shared = verify_regression(j, finalist)
    require(
        digest(shared) == freeze["regression"]
        and (not j.get("final_complete") or j.get("final_complete")["regression"] == shared),
        "shared gate receipt drift",
    )
    model = read(j.get("model"))
    require(
        digest(model) == j.get("model_hash") == freeze["model"]
        and model.get("local") is True
        and model["concurrency"] == 1
        and sha(model["runtime"]["binary"]) == model["runtime"]["hash"],
        "local model evidence drift",
    )
    if not freeze["control_only"]:
        require(
            finalist["state"] == "accepted"
            and strict_loads(finalist["review"])["decision"] == "accept"
            and strict_loads(finalist["outcome"])["passed"],
            "candidate not independently promoted",
        )
    order = j.unseal()
    plan = compare_plan(order, reference, Path(j.get("original_probe")), manifest)
    saved = j.rows("SELECT planned FROM launches WHERE group_name='final' ORDER BY position")
    require([strict_loads(x["planned"]) for x in saved] == plan, "final schedule differs")
    data = j.results("final")
    for row, expected in zip(data, plan, strict=True):
        if row["state"] == "verified":
            check_evidence(row, expected)
    computed = paired(data, order, final=True)
    require(
        j.get("holdout") == computed == read(j.root / "analyses" / "holdout.json"), "final analysis changed"
    )
    second = adjudicate(data, order, computed)
    require(
        second.get("verified") is True
        and j.get("independent_stats") == second == read(j.root / "analyses" / "independent.json"),
        "raw-tick and episode analysis did not agree",
    )
    saved_cold = j.get("cold", [])
    require(len(saved_cold) == 10 and len({r["seed"] for r in saved_cold}) == 10, "cold launch count")
    for i in range(10):
        rows = j.results(f"cold-{i:02}")
        require(len(rows) == 2 and [r["arm"] for r in rows] == ["first", "second"], "cold launch coverage")
        item = saved_cold[i]
        require(
            item["first"] == rows[0].get("wall_ms")
            and item["second"] == rows[1].get("wall_ms")
            and item["passed"]
            and item["seed"] == rows[0]["seed"],
            "cold launch report drift",
        )
        for row in rows:
            check_evidence(row)
            require(
                row["revision"] == freeze["revision"]
                and row["config"] == freeze["config"]
                and row["build_digest"] == item["build"],
                "different cold launch experiment",
            )
        require(
            rows[0]["seed"] == rows[1]["seed"]
            and rows[0]["games"] == rows[1]["games"]
            and rows[0]["policy"] == rows[1]["policy"],
            "independent build does not reproduce",
        )
    return True


def done(j):
    j.chain()
    j.verify_contract()
    require(not stale(j), "stale code")
    require(j.get("finished") and j.get("final_complete"), "campaign incomplete")
    require(recheck_final(j), "no finalist")
    verify_roles(j, final=True)
    result = gates(j)
    require(
        all(result.values()), "unverified objectives: " + ", ".join(k for k, v in result.items() if not v)
    )
    return "PASS 32 agents, 24 h, 100 pairs, quality, parity and verified sub-500 ms"


def write_snapshot(j):
    data = snapshot(j)
    atomic(j.root / "dashboard.html", render(data))
    return data


def markdown(data):
    h = data["holdout"] or {}
    lines = [
        "# MetalSwarm local run report",
        "",
        f"State **{data['state']}**. Phase **{data['phase']}**.",
        f"Reference \u0060{PIN}\u0060. Engine \u0060{data['engine'] or 'unrecorded'}\u0060.",
        "",
    ]
    if data.get("reason"):
        lines.extend([data["reason"], ""])
    lines += ["| Objective | Status |", "|---|---|"]
    lines.extend(
        f"| {label} | {'PASS' if v else 'Not established'} |" for label, v in data["gates"].items()
    )
    c = data["coverage"]
    lines += [
        "",
        f"Recorded coverage {c['observed'] / 3600:.3f} hours. Downtime {c['downtime']:.1f} seconds.",
        f"{data['agents']['credited']} of 32 agents made attributable decisions. "
        f"{data['participation']['total']} acted after the clock started.",
        "",
        "## Evidence",
        "",
        f"Final paired launch records independently verified: {data['final_count']} of 200.",
        "The endpoint is fixed-budget launch to the verified final export. No first crossing is inferred.",
        "",
    ]
    if data.get("capacity"):
        cap = data["capacity"]
        lines += [
            "### Final validation budget",
            "",
            f"Mean wait before reservation was {cap['mean_wait_s']:.1f} s over {cap['observations']} launches. "
            f"Mean time from reservation through independent audit was {cap['mean_occupied_s']:.1f} s. "
            f"The scheduler allowed {(c['deadline'] - cap['freeze_by']) / 3600:.2f} h for the "
            f"{cap['validation_slots']} validation launches and their builds.",
            "Observed waits put completion at risk."
            if cap["at_risk"]
            else "Actual coverage is recorded separately.",
            "",
        ]
    if data.get("controls"):
        base = data["controls"]
        lines += [
            "### Fresh baseline",
            "",
            f"Median {base['stages']['wall_ms']['median']:.3f} ms, {base['successes']}/{base['count']} at 700.",
            "",
        ]
    if h.get("complete"):
        alt, ci = h["candidate"], h["bootstrap"]
        lines += [
            "### Frozen decision",
            "",
            f"Candidate \u0060{data['revision']}\u0060.",
            f"Median {alt['latency_ms']['median']:.3f} ms, one-sided upper 95% {ci['upper95_ms']:.3f} ms. "
            f"p90 {alt['latency_ms']['p90']:.3f} ms, p95 {alt['latency_ms']['p95']:.3f} ms, "
            f"worst {alt['latency_ms']['worst']:.3f} ms.",
            f"Mean score {alt['points']['mean']:.4f}, {alt['successes']}/100 at 700. "
            f"Paired mean difference {ci['mean_delta_points']:.4f}, lower 95% {ci['lower95_delta_points']:.4f}.",
            f"Quality decision **{h['quality_label']}**.",
            "",
            "The paired bootstrap resampled training seeds 20,000 times.",
            "",
        ]
        second = data.get("referee") or {}
        if second.get("verified"):
            bounds = second["two_sided_95"]
            lines.extend(
                [
                    "A separate calculation from integer wall-clock ticks and ordered game records agreed with every decision.",
                    "Descriptive two-sided 95% intervals follow. Only the preregistered one-sided bounds decide acceptance.",
                    "",
                ]
            )
            for key, label in (
                ("median_ms", "Candidate median, ms"),
                ("paired_median_saving_ms", "Paired median saving, ms"),
                ("paired_mean_score_difference", "Paired change in mean points"),
            ):
                low, high = bounds[key]
                lines.append(f"- {label} from {low:.5f} to {high:.5f}")
            lines.append("")
        else:
            lines.extend(["**Independent statistical review unverified. No acceptance.**", ""])
        for target, t in h["targets"].items():
            lines.append(
                f"- {target} ms. Joint fraction {t['joint']:.1%}. Median-only result {t['median_only']}. "
                f"Statistical eligibility {t['eligible']}."
            )
        lines += ["", f"Gap from 500 ms {alt['latency_ms']['median'] - 500:+.3f} ms.", ""]
    else:
        lines += [
            "No complete final comparison. Latency, quality bounds and the practical M4 limit remain unknown.",
            "",
        ]
    if data.get("profile"):
        info = data["profile"]
        lines += ["## Separate profiling runs", ""]
        for key in ("startup_ms", "checkpoint_ms", "export_ms", "queue_ms", "instrumented_tail_ms"):
            if key in info:
                lines.append(
                    f"- {key.replace('_ms', '').replace('_', ' ').capitalize()} {info[key]:.3f} ms."
                )
        lines += ["", "The profiling binaries have no timing credit.", ""]
    if data.get("cold"):
        lines += ["### First and second launches", ""]
        for name in ("first", "second"):
            vals = [r[name] for r in data["cold"] if r[name] is not None]
            if vals:
                lines.append(
                    f"- {name.title()} launches, n={len(vals)}, median {statistics.median(vals):.3f} ms."
                )
    lines += [
        "",
        "## Local artifacts",
        "",
        "Inspect the SQLite journal, the CSV exports, and the per-launch raw files. "
        "First and second launches, diagnostic builds, archive replays and development pairs are separate.",
        "",
        "## Next research",
        "",
    ]
    discoveries = data.get("memory", [])
    if discoveries:
        lines += ["### Recent peer review", ""]
        for m in discoveries[:10]:
            detail = m.get("detail", {})
            # Do not insert unrestricted model prose or markup into the report.
            if type(detail.get("experiment")) is int and type(detail.get("saving_ms")) in (int, float):
                lines.append(
                    f"- Experiment {detail['experiment']} was {detail['status']}. "
                    f"Paired saving {detail['saving_ms']:.3f} ms. See the recorded reasoning in memory.csv."
                )
        lines.append("")
    if data.get("ablations"):
        lines += ["### Ablations", ""]
        for x in data["ablations"]:
            info = x["measurement"]
            lines.append(
                f"- {x['group']} was {info['state']}."
                + (f" Paired saving {info['saving_ms']:.3f} ms." if "saving_ms" in info else "")
            )
        lines.append("")
    if data.get("budgets"):
        ms = data["budgets"]
        slow = max(("engine_ms", "eval_ms", "overhead_ms"), key=lambda k: ms.get(k, {}).get("median", 0))
        lines.append(
            f"The largest measured stage in the {data['budget_source'].lower()} was {slow} at {ms[slow]['median']:.3f} ms. "
            "Recheck it on matching exports before proposing another change."
        )
    else:
        lines.append(
            "Reproduce the fresh baseline and complete the pilot before selecting an optimization."
        )
    return "\n".join(lines) + "\n"


def pair_table(trials):
    """One row for each planned paired training seed. Failures stay visible."""
    columns = ["pair", "seed", "order"]
    fields = (
        "state",
        "revision",
        "wall_ms",
        "engine_ms",
        "exit_ms",
        "eval_ms",
        "score",
        "decisions",
        "truncated",
        "steps",
        "policy",
        "games",
        "audit_ms",
        "error",
        "folder",
    )
    for arm in ("baseline", "candidate"):
        columns.extend(arm + "_" + k for k in fields)
    columns.extend(["score_difference", "saving_ms", "identical", "joint"])
    groups = {}
    for launch in trials:
        if launch["group_name"] != "final":
            continue
        index = launch["position"] // 2
        pair = groups.setdefault(
            index, dict(pair=index + 1, seed=launch["seed"], order=launch["arm"] + " first")
        )
        arm = launch["arm"]
        require(
            arm in ("baseline", "candidate")
            and pair["seed"] == launch["seed"]
            and arm + "_state" not in pair,
            "broken pair order",
        )
        pair.update({arm + "_" + k: launch.get(k) for k in fields})
    for pair in groups.values():
        if pair.get("baseline_state") == pair.get("candidate_state") == "verified":
            pair.update(
                score_difference=pair["candidate_score"] - pair["baseline_score"],
                saving_ms=pair["baseline_wall_ms"] - pair["candidate_wall_ms"],
                identical=all(pair["baseline_" + k] == pair["candidate_" + k] for k in ("games", "policy")),
                joint=pair["candidate_score"] >= 700 and pair["candidate_wall_ms"] < 500,
            )
    return [groups[i] for i in sorted(groups)], columns


def report(j):
    folder = j.root / "report"
    folder.mkdir(exist_ok=True)
    j.set("stale", stale(j))
    if j.get("final_complete") and j.get("evidence_rechecked"):
        try:
            require(recheck_final(j), "final evidence unavailable")
        except (ValueError, KeyError, TypeError, OSError) as exc:
            j.set("evidence_rechecked", False)
            j.set("blocker", f"Final evidence no longer verifies. {exc}")
            j.log("final_recheck_failed", dict(error=str(exc)), actor="referee")
    try:
        with j.tx():
            work = credited_work(j)
            history = j.chain()
    except (ValueError, KeyError, TypeError, OSError) as exc:
        work = []
        history = j.chain()
        j.set("activity_error", "Contribution audit failed. " + str(exc))
    export_table(folder / "contributions.csv", work, FIELDS)
    data = write_snapshot(j)
    atomic(folder / "summary.json", data)
    atomic(folder / "REPORT.md", markdown(data).encode())
    for name in ("agents", "memory", "inference", "experiments", "resources", "events", "clocks", "jobs"):
        rows = j.rows(f"SELECT * FROM {name}")
        columns = [x["name"] for x in j.rows(f"PRAGMA table_info({name})")]
        export_table(folder / (name + ".csv"), rows, columns)
    trials = []
    for rec in j.rows("SELECT * FROM launches ORDER BY id"):
        if rec["group_name"] == "final" and not j.get("freeze"):
            continue
        data = strict_loads(rec.pop("evidence") or "{}")
        trials.append(rec | data)
    columns = list(
        dict.fromkeys(
            [
                "id",
                "group_name",
                "position",
                "seed",
                "arm",
                "state",
                "revision",
                "wall_ms",
                "score",
                "audit",
                "probe",
                "error",
            ]
            + [k for r in trials for k in r]
        )
    )
    export_table(folder / "all-launches.csv", trials, columns)
    export_table(folder / "final-launches.csv", [r for r in trials if r["group_name"] == "final"], columns)
    pairs, pair_columns = pair_table(trials)
    export_table(folder / "final-pairs.csv", pairs, pair_columns)
    export_table(
        folder / "cold.csv",
        j.get("cold", []),
        ["group", "seed", "revision", "build", "first", "second", "passed"],
    )
    ablations = [
        dict(group=r["key"][9:]) | strict_loads(r["value"])
        for r in j.rows("SELECT key,value FROM meta WHERE key LIKE 'analysis:ablate-%' ORDER BY rowid")
    ]
    export_table(folder / "ablations.csv", ablations, None if ablations else ["group", "state"])
    export_table(
        folder / "designs.csv",
        all_designs(j),
        [
            "id",
            "author",
            "peer",
            "state",
            "updated",
            "call",
            "proposal",
            "review",
            "experiment",
            "duplicate",
            "reason",
        ],
    )
    atomic(folder / "hypotheses.json", j.rows("SELECT * FROM experiments ORDER BY id"))
    if j.get("hardware"):
        atomic(folder / "host.json", j.get("hardware"))
    if j.get("model"):
        atomic(folder / "model.json", read(j.get("model")))
    if j.get("holdout"):
        atomic(folder / "statistics.json", j.get("holdout"))
    if j.get("independent_stats"):
        atomic(folder / "independent-statistics.json", j.get("independent_stats"))
    if j.get("freeze"):
        rev = j.get("freeze")["revision"]
        atomic(folder / "candidate.patch", git(REPO, "format-patch", "-1", "--stdout", rev, binary=True))
    if j.get("engine"):
        atomic(
            folder / "engine.patch",
            git(
                REPO,
                "diff",
                "--binary",
                PIN,
                j.get("engine"),
                "--",
                "tools/metalswarm",
                "bench/metalswarm",
                binary=True,
            ),
        )
    details = {}
    for sub in (
        "analyses",
        "trials",
        "patches",
        "builds",
        "profiles",
        "regression",
        "faults",
        "baseline",
        "models",
    ):
        if (j.root / sub).exists():
            details[sub] = inventory(j.root / sub, exclude={"__pycache__"})
    atomic(
        folder / "manifest.json",
        dict(
            chain=history,
            contract=j.get("contract"),
            raw=details,
            commitment=j.get("commitment"),
            reference=j.get("reference_digest"),
            files={f.name: sha(f) for f in folder.iterdir() if f.is_file() and f.name != "manifest.json"},
        ),
    )
    return folder / "REPORT.md"
