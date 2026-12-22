"""Test whether a local model can use recorded evidence. No campaign jobs or agent credit."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from statistics import median

from .common import (
    REPO,
    Blocked,
    Invalid,
    finite,
    git,
    read,
    require,
    seal,
    sha,
    strict_loads,
)
from .local.notebook import completion_prompt
from .models import LocalModel, infer
from .monitor import problems, sample
from .recipes import BASE, CPU, edit
from .research import (
    check_contribution,
    object_only,
    original_explanation,
    prompt_context,
    rejected_decision,
    substantive,
)
from .statistics import stage_budgets
from .store import Journal
from .workspace import pin_engine, source_check, verify_engine


def cases(lab):
    historical = read(lab / "records/published/historical.json")
    profile = read(lab / "records/archived-probes/result.json")
    require(
        historical["kind"] == "archive audit only" and profile["complete"] and not profile["eligible"],
        "archival diagnostic inputs only",
    )
    stages = stage_budgets(historical["rows"])
    components = {
        name: round(value, 2)
        for name, value in sorted(profile["estimates_ms"].items(), key=lambda t: -t[1])[:6]
    }
    actual = dict(
        source="archival data only",
        stage_estimates_ms=components,
        median_idle_lane_percent=round(median(r["inactive_percent"] for r in profile["profiles"]), 2),
    )
    with (REPO / "bench/metalswarm/prior-trials.csv").open() as f:
        records = {int(r["trial"]): r for r in csv.DictReader(f)}
    thirteen, fourteen = records[13], records[14]
    require(
        thirteen["pairs"] == "0" and float(fourteen["descriptive_wall_lower95_ms"]) < 0,
        "earlier outcomes changed",
    )
    return stages, [
        ("startup-03", "analysis", actual),
        (
            "cpu-01",
            "proposal",
            dict(
                bottleneck=actual,
                defaults={k: BASE[k] for k in CPU},
                scope=dict(
                    scorer=["queue", "packed"],
                    workers=list(range(1, 11)),
                    lanes=[4, 8, 12, 16],
                    encoder=["dense", "sparse"],
                    projection=["runtime", "ordered"],
                    optimization=[2, 3],
                ),
            ),
        ),
        (
            "coord-01",
            "integration",
            dict(
                historical=True,
                change=thirteen["description"],
                observed=thirteen["reason"],
                paired_runs=int(thirteen["pairs"]),
            ),
        ),
        (
            "review-01",
            "review",
            dict(
                historical=True,
                change=fourteen["description"],
                paired_runs=int(fourteen["pairs"]),
                saving_ms=float(fourteen["wall_paired_saving_ms"]),
                lower95_saving_ms=float(fourteen["descriptive_wall_lower95_ms"]),
                cpu_saving_ms=float(fourteen["verification_paired_saving_ms"]),
                all_700=fourteen["all_700"],
            ),
        ),
    ]


def examine(j, agent, task, prompt, reply):
    obj = object_only(reply)
    substantive(obj, task, j.get("bottlenecks"))
    original_explanation(prompt, task, obj)
    check_contribution(j, agent, task, obj)
    if task in ("analysis", "proposal"):
        require(
            0 < finite(obj["saving_ms"], "forecast") < j.get("bottlenecks")["wall_ms"]["median"],
            "estimate outside clock",
        )
        if task == "proposal":
            require(
                obj["parents"] == []
                and isinstance(obj["edits"], dict)
                and set(obj["edits"]) <= CPU
                and edit(BASE, obj["edits"])["scorer"] == "packed",
                "not an executable CPU proposal",
            )
    elif task == "integration":
        require(obj["decision"] == "reject", "integration approved an edit with no eligible outputs")
    else:
        require(obj["decision"] in ("inconclusive", "reject"), "review approved uncertain historical data")
    return obj


def assess(lab, root, manifest):
    lab = Path(lab).resolve()
    root = Path(root).resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    stages, specs = cases(lab)
    require(
        manifest["local"] is True and manifest["concurrency"] == 1 and manifest["communication"] == "stdio",
        "one direct on-device model required",
    )
    model = LocalModel(manifest, root / "adapter.log")
    calls = []
    with Journal(root, create=True) as j:
        j.set("engine", source_check())
        pin_engine(j)
        j.set("phase", "local model assessment")
        j.set("bottlenecks", stages)
        j.register()
        seal(root / "manifest.json", manifest)
        seal(
            root / "assessment.json",
            dict(cases=specs, credit=False, engine=j.get("engine"), model=sha(root / "manifest.json")),
        )

        def guard():
            j.beat()
            if j.get("requested") == "stop":
                raise Blocked("operator stop")

        try:
            for agent, task, evidence in specs:
                verify_engine(j)
                require(j.get("engine") == git(REPO, "rev-parse", "HEAD"), "engine changed")
                for _ in range(240):
                    s = sample(root, 0.4, pressure=False)
                    if (
                        s["cpu"] is not None
                        and s["cpu"] < 32
                        and s["available_mb"] > 3600
                        and s["thermal"] == "nominal"
                        and not problems(s, timing=False)
                    ):
                        break
                    guard()
                    time.sleep(5)
                else:
                    raise Blocked("CPU busy during the model assessment")
                j.observe(s)
                ctx = prompt_context(j, j.one("SELECT * FROM agents WHERE id=?", agent))
                prompt, prefix = completion_prompt(ctx, task, evidence)
                try:
                    text, cid = infer(j, model, agent, task, prompt, prefix=prefix, heartbeat=guard)
                except (Blocked, Invalid) as exc:
                    j.log("diagnostic_interruption", dict(agent=agent, task=task, reason=str(exc)))
                    if "timeout" in str(exc) or "inference limit" in str(exc):
                        continue
                    raise
                try:
                    examine(j, agent, task, prompt + prefix, text)
                except (TypeError, KeyError, ValueError, OverflowError) as exc:
                    rejected_decision(j, agent, cid, str(exc))
                else:
                    with j.tx():
                        j.db.execute("UPDATE inference SET state='diagnostic' WHERE id=?", (cid,))
                        j.db.execute("UPDATE agents SET phase='diagnostic' WHERE id=?", (agent,))
                        j.event(
                            agent,
                            "assessment_only",
                            dict(id=cid, credit=False, semantic_review_needed=True),
                        )
                j.checkpoint()
                print(agent, task, text[:640], flush=True)
        finally:
            model.dispose()
            calls = j.rows(
                "SELECT id,agent,task,state,elapsed,input_tokens,output_tokens,error FROM inference ORDER BY id"
            )
            require(
                not j.get("start")
                and not j.one("SELECT id FROM launches")
                and not j.one("SELECT id FROM agents WHERE contributions!=0 OR decisions!=0"),
                "unearned credit",
            )
            evidence = [
                strict_loads(e["detail"])
                for e in j.rows("SELECT detail FROM events WHERE kind='inference_completed'")
            ]
            report = dict(
                calls=calls,
                measurements=evidence,
                semantic_review_required=True,
                chain=j.chain(),
                campaign_credit=0,
            )
            seal(root / "result.json", report)
            j.checkpoint()
    return report
