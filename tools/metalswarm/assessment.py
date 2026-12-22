"""Test whether a local model can use recorded evidence. No campaign jobs or agent credit."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from statistics import median

from .common import (
    MACHINE,
    REPO,
    Blocked,
    Invalid,
    digest,
    finite,
    free_gb,
    git,
    lock,
    read,
    require,
    seal,
    sha,
    strict_loads,
)
from .local.notebook import completion_prompt
from .models import LocalModel, describe, files_for, infer
from .monitor import problems, sample
from .recipes import BASE, CPU, edit
from .research import (
    check_contribution,
    executable_test,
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
    executable_test(obj, task)
    return obj


def run_assessment(args):
    """Build a fresh adapter and check the actual supplied local model against historical evidence."""
    from .local.build import build

    lab = args.lab.expanduser().resolve()
    root = args.out.expanduser().resolve()
    require(
        not root.is_relative_to(lab / "records")
        and not root.is_relative_to(lab / "jobs")
        and not root.is_relative_to(lab / "prerequisites"),
        "choose an output outside recorded evidence",
    )
    require(not root.exists(), "choose a new assessment directory")
    cases(lab)
    files = files_for(args.backend, args.model, args.tokenizer, args.tokenizer_python)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    runtime = build(args.backend, root / "runtime", args.met4l.expanduser() if args.met4l else None)
    with lock(MACHINE):
        manifest = describe(args.backend, runtime, files)
    return assess(lab, root / "observations", manifest, interview=args.interview, stage=args.stage_experts)


def verify_role_history(root):
    """Verify the original diagnostic, then reapply the stricter guards to the stored text."""
    root = Path(root)
    saved = read(root / "result.json")
    review = read(root / "review.json")
    require(
        review["report"] == sha(root / "result.json")
        and not review["eligible"]
        and saved["campaign_credit"] == 0
        and review["qualified"] == 0,
        "role assessment status",
    )
    with Journal(root, readonly=True) as j:
        records = j.rows("SELECT * FROM inference ORDER BY id")
        require(
            j.chain() == saved["chain"]
            and len(records) == 4
            and not j.get("start")
            and not j.one("SELECT id FROM launches")
            and not j.one("SELECT id FROM agents WHERE contributions!=0"),
            "role diagnostic history changed",
        )
        for rec, call, second in zip(records, saved["calls"], review["failures"], strict=True):
            require(
                all(rec[k] == v for k, v in call.items())
                and rec["agent"] == second["agent"]
                and rec["task"] == second["task"]
                and not second["qualified"]
                and digest(rec["response"].encode()) == second["message_hash"]
                and digest(rec["prompt"].encode()) == rec["prompt_hash"],
                "archived model response drift",
            )
            try:
                examine(j, rec["agent"], rec["task"], rec["prompt"], rec["response"])
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                require(str(exc) == second["guard"], "diagnostic guard drift")
            else:
                raise Invalid("a previously disqualified answer passed")
    return len(records)


def assess(lab, root, manifest, *, interview=False, stage=False):
    lab = Path(lab).resolve()
    root = Path(root).resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    stages, specs = cases(lab)
    require(
        manifest["local"] is True and manifest["concurrency"] == 1 and manifest["communication"] == "stdio",
        "one direct on-device model required",
    )
    from .local.interview import Interview, questionnaire

    require(
        not (stage or interview) or manifest["backend"] == "met4l",
        "interview and staging require met4L",
    )
    model = (Interview if interview else LocalModel)(manifest, root / "adapter.log")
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
            dict(
                cases=specs,
                credit=False,
                engine=j.get("engine"),
                model=sha(root / "manifest.json"),
                interview=interview,
                stage=stage,
            ),
        )

        def guard():
            j.beat()
            if stage:
                require(free_gb(root) > 8, "low storage while running diagnostic")
            if j.get("requested") == "stop":
                raise Blocked("operator stop")

        try:
            if stage:
                with lock(MACHINE):
                    receipt = model.stage(root, reserve=10, heartbeat=guard)
                    seal(root / "staging.json", receipt)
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
                if interview:
                    prompt, prefix = questionnaire(ctx, task, evidence), ""
                else:
                    prompt, prefix = completion_prompt(ctx, task, evidence)
                if model.kind != "met4l":
                    prefix = ""
                    prompt = "Reply with only a single valid JSON entry for the current case.\n" + prompt
                try:
                    text, cid = infer(j, model, agent, task, prompt, prefix=prefix, heartbeat=guard)
                except (Blocked, Invalid) as exc:
                    j.log("diagnostic_interruption", dict(agent=agent, task=task, reason=str(exc)))
                    if "timeout" in str(exc) or "inference limit" in str(exc):
                        continue
                    raise
                try:
                    if interview:
                        detail = j.one(
                            "SELECT detail FROM events WHERE actor=? AND kind='inference_completed' ORDER BY seq DESC LIMIT 1",
                            agent,
                        )
                        measurement = strict_loads(detail["detail"])
                        require(
                            measurement["id"] == cid
                            and all(x["stop"] in ("line", "eos") for x in measurement["transcript"]),
                            "truncated or repeating answer",
                        )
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
            if stage:
                require(model.cache is None, "anonymous stage still present")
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


def interview_review(folder):
    """Rebuild all typed replies and guards from the uncredited CPU interview."""
    from .common import HERE, canonical
    from .local.interview import ORDER, answer

    root = Path(folder) / "observations"
    run = read(root / "result.json")
    transcript = read(root / "token-replay.json")
    manifest = read(root / "manifest.json")
    plan = read(root / "assessment.json")
    staging = read(root / "staging.json")
    command = read(root.parent / "command.json")
    require(
        plan["interview"]
        and plan["stage"]
        and not plan["credit"]
        and run["campaign_credit"] == 0
        and plan["model"] == sha(root / "manifest.json")
        and manifest["backend"] == "met4l"
        and manifest["local"] is True
        and manifest["concurrency"] == 1
        and sha(root.parent / "runtime/inference") == manifest["runtime"]["hash"]
        and staging == command["stage"]
        and staging["anonymous"]
        and staging["remaining_gib"] >= 10
        and staging["sha256"] == manifest["files"]["experts"]["sha256"]
        and command["exit_code"] == 2,
        "interview adapter or isolation drift",
    )
    turns = [field for call in run["measurements"] for field in call["transcript"]]
    require(
        transcript
        == dict(
            matched=len(turns),
            tokens=sum(len(f["tokens"]) for f in turns),
            raw=digest([f["raw"] for f in turns]),
            tokenizer=manifest["files"]["tokenizer"]["sha256"],
            interpreter=manifest["files"]["python"]["sha256"],
            codec=sha(HERE / "local/tokenizer.py"),
            observations=sha(root / "result.json"),
            eligible=False,
        ),
        "interview decoding receipt drift",
    )
    outcomes = []
    with Journal(root, readonly=True) as j:
        require(
            j.chain() == run["chain"]
            and not j.get("start")
            and not j.one("SELECT id FROM launches")
            and not j.one("SELECT id FROM agents WHERE contributions!=0 OR decisions!=0"),
            "unearned interview credit",
        )
        rows = j.rows("SELECT * FROM inference ORDER BY id")
        require(len(rows) == 4, "incomplete interview")
        for row, call, trace, case in zip(
            rows, run["calls"], run["measurements"], plan["cases"], strict=True
        ):
            task = row["task"]
            fields = trace["transcript"]
            require(
                all(row[k] == v for k, v in call.items())
                and [row["agent"], task] == case[:2]
                and digest(row["prompt"].encode()) == row["prompt_hash"]
                and trace["id"] == row["id"]
                and tuple(t["field"] for t in fields) == ORDER[task]
                and trace["output_tokens"] == row["output_tokens"] == sum(len(t["tokens"]) for t in fields),
                "interview does not match journal",
            )
            typed = {x["field"]: answer(x["field"], x["raw"].partition("\n")[0]) for x in fields}
            if task == "proposal":
                typed["parents"] = []
            require(canonical(typed) == row["response"], "assembled interview response drift")
            try:
                require(all(x["stop"] in ("line", "eos") for x in fields), "truncated or repeating answer")
                examine(j, row["agent"], task, row["prompt"], row["response"])
            except (TypeError, ValueError, KeyError, OverflowError) as exc:
                verdict = str(exc)
            else:
                raise Invalid("archived invalid interview passed guard")
            outcomes.append(
                dict(
                    agent=row["agent"],
                    task=task,
                    initial=call["state"],
                    guard=verdict,
                    seconds=call["elapsed"],
                    tokens=row["output_tokens"],
                    message=digest(row["response"].encode()),
                )
            )
        samples = [strict_loads(row["detail"]) for row in j.rows("SELECT detail FROM resources")]
    return dict(
        eligible=False,
        campaign_credit=0,
        qualified=0,
        protocol="Field-by-field CPU decoder diagnostic",
        prompts=len(rows),
        fields=transcript["matched"],
        tokens=transcript["tokens"],
        worker_seconds=sum(r["seconds"] for r in outcomes),
        checks=outcomes,
        thermal_nominal=sum(s["thermal"] == "nominal" for s in samples),
        samples=len(samples),
        min_available_mb=min(s["available_mb"] for s in samples),
        max_child_mb=max(s["peak_child_mb"] for s in samples),
        staging_s=staging["seconds"],
        staging_anonymous=staging["anonymous"],
        result=sha(root / "result.json"),
        tokens_rechecked=sha(root / "token-replay.json"),
    )
