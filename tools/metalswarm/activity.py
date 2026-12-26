"""Reconstruct credit from the append-only event chain and each worker's local model transcript."""

from __future__ import annotations

from collections import Counter

from .common import canonical, digest, finite, read, require, strict_loads
from .roles import PILOT, ROLES

FIELDS = [
    "call",
    "agent",
    "task",
    "model",
    "phase",
    "at",
    "elapsed",
    "output_tokens",
    "experiment",
    "design",
    "verdict",
    "request_sha256",
    "response_sha256",
    "event_hash",
]
TASKS = {"analysis", "proposal", "review", "integration"}


def credited_work(j):
    j.chain()
    events = {}
    decisions = set()
    for event in j.rows(
        "SELECT * FROM events WHERE kind IN ('decision','inference_started','inference_completed') ORDER BY seq"
    ):
        data = strict_loads(event["detail"])
        is_decision = event["kind"] == "decision"
        call = data["call"] if is_decision else data["id"]
        key = (call, event["kind"])
        require(key not in events, "duplicate model receipt")
        events[key] = (event, data)
        if is_decision:
            decisions.add(call)
    counts = Counter()
    notes = Counter(
        (m["agent"], m["topic"], m["detail"])
        for m in j.rows(
            "SELECT * FROM memory WHERE topic IN ('analysis','proposal','integration','review')"
        )
    )
    rows = j.rows("SELECT * FROM inference WHERE state='used' ORDER BY id")
    require(decisions == {x["id"] for x in rows}, "decision events and local model credit disagree")
    if rows:
        require(j.get("model"), "attributable model missing")
        model = read(j.get("model"))
        require(
            model["local"] is True
            and model["concurrency"] == 1
            and model["communication"] == "stdio"
            and digest(model) == j.get("model_hash"),
            "decision source is not a pinned local model",
        )
    work = []
    last = 0
    for row in rows:
        call = row["id"]
        agent = row["agent"]
        task = row["task"]
        require(
            agent in ROLES and task in TASKS and row["model"] == model["model"],
            "wrong decision owner or model",
        )
        for tag in ("inference_started", "inference_completed", "decision"):
            require((call, tag) in events and events[call, tag][0]["actor"] == agent, "unattributed call")
        begin, sent = events[call, "inference_started"]
        end, received = events[call, "inference_completed"]
        decision, result = events[call, "decision"]
        require(
            last < begin["seq"] < end["seq"] < decision["seq"],
            "overlapping credited calls or reversed decision",
        )
        last = decision["seq"]
        require(
            sent["task"] == result["task"] == task
            and sent["concurrency"] == 1
            and sent["model_hash"] == j.get("model_hash")
            and sent["submitted"] == row["at"]
            and row["prompt"]
            and digest(row["prompt"].encode()) == row["prompt_hash"] == sent["request_sha256"]
            and row["response"]
            and digest(row["response"].encode()) == received["response_sha256"]
            and finite(row["elapsed"], "inference time") == received["elapsed"] > 0
            and received["input_tokens"] == row["input_tokens"]
            and received["output_tokens"] == row["output_tokens"]
            and (row["output_tokens"] is None or 0 < row["output_tokens"] <= model["max_tokens"]),
            "local decision transcript differs from immutable receipts",
        )
        detail = result["contribution"]
        key = (agent, task, canonical(detail))
        require(
            notes[key] > 0 and not ({"duplicate", "research"} & set(detail)),
            "decision missing from agent history",
        )
        notes[key] -= 1
        counts[agent] += 1
        during = j.get("start") is not None and row["at"] >= j.get("start")
        require(not during or row["at"] < j.get("freeze_by"), "credit after research closed")
        work.append(
            dict(
                call=call,
                agent=agent,
                task=task,
                model=row["model"],
                phase="campaign" if during else "setup",
                at=row["at"],
                elapsed=row["elapsed"],
                output_tokens=row["output_tokens"],
                experiment=detail.get("id"),
                design=detail.get("design_id"),
                verdict=detail.get("decision"),
                request_sha256=row["prompt_hash"],
                response_sha256=received["response_sha256"],
                event_hash=decision["hash"],
            )
        )
    agents = j.rows("SELECT id,contributions,decisions FROM agents")
    require(
        set(counts) <= {a["id"] for a in agents}
        and all(a["contributions"] == a["decisions"] == counts[a["id"]] for a in agents),
        "unearned decision counter",
    )
    return work


def verify_roles(j, *, pilot=False, final=False):
    work = credited_work(j)
    required = set(PILOT if pilot else ROLES)
    require(
        required <= {c["agent"] for c in work if c["phase"] == "setup"},
        "unconfirmed prelaunch contributions",
    )
    if final:
        require(
            set(ROLES) == {c["agent"] for c in work if c["phase"] == "campaign"},
            "unconfirmed campaign contributions",
        )
    for exp in j.rows(
        "SELECT id,owner,reviewer,kind,state FROM experiments WHERE state='accepted' OR (kind='pilot' AND review IS NOT NULL)"
    ):
        related = [r for r in work if r["experiment"] == exp["id"]]
        authored = [x for x in related if x["task"] == "proposal"]
        integrated = [x for x in related if x["task"] == "integration"]
        reviews = [x for x in related if x["task"] == "review"]
        if exp["kind"] != "ablation":
            require(len(authored) == 1 and authored[0]["agent"] == exp["owner"], "unattributed proposal")
        require(
            len(integrated) == 1
            and integrated[0]["verdict"] == "build"
            and integrated[0]["agent"] != exp["owner"],
            "missing independent integration decision",
        )
        require(
            len(reviews) == 1
            and reviews[0]["agent"] == exp["reviewer"]
            and exp["reviewer"] != exp["owner"]
            and reviews[0]["call"] > integrated[0]["call"]
            and (exp["state"] != "accepted" or reviews[0]["verdict"] == "accept"),
            "missing independent review",
        )
    return work
