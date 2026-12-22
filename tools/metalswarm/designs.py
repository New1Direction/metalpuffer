"""Durable peer review for open-ended designs before they can become experiments.

These records authorize a scoped proposal only. An independent integration
decision and the normal verification pipeline remain mandatory.
"""

from __future__ import annotations

import re
import time

from .common import digest, require, strict_loads


def fingerprint(description):
    normalized = " ".join(re.findall(r"\w+", description.casefold()))
    require(len(normalized.split()) >= 5, "design needs an implementation mechanism")
    return "idea-text:" + digest(normalized)


def all_designs(j, limit=None):
    sql = "SELECT value FROM meta WHERE key GLOB 'idea:[0-9]*' ORDER BY rowid DESC"
    rows = j.rows(sql) if limit is None else j.rows(sql + " LIMIT ?", limit)
    return [strict_loads(row["value"]) for row in rows]


def fetch(j, number):
    obj = j.get(f"idea:{number}")
    require(obj and obj["id"] == number and obj["author"] != obj["peer"], "unknown or conflicted design")
    return obj


def submit(j, agent, number, detail, call):
    require(j.db.in_transaction and not j.get("freeze"), "design intake unavailable")
    identity = fingerprint(detail["research"])
    require(j.get(identity) is None, "repeated design")
    peer = "coord-01" if agent != "coord-01" else "coord-02"
    require(j.one("SELECT id FROM agents WHERE id=?", peer), "peer unavailable")
    item = dict(
        id=number,
        author=agent,
        peer=peer,
        call=call,
        proposal=detail,
        state="waiting",
        updated=time.time(),
        review=None,
        experiment=None,
    )
    j.set(f"idea:{number}", item)
    j.set(identity, number)
    j.set("open_designs", j.get("open_designs", []) + [number])
    j.event(agent, "design_queued", dict(id=number, peer=peer, call=call))


def task(j):
    pending = j.get("open_designs", [])
    if not pending:
        return None
    item = fetch(j, pending[0])
    require(item["state"] in ("waiting", "recommended"), "closed design left on queue")
    review = item["state"] == "waiting"
    return dict(
        action="design_review" if review else "formalize",
        design_id=item["id"],
        agent=item["peer"] if review else item["author"],
    )


def transition(j, number, agent, state, **evidence):
    """Commit decision, provenance and queue movement in the same journal transaction as inference."""
    require(j.db.in_transaction and not j.get("freeze"), "design transition unavailable")
    item = fetch(j, number)
    pending = j.get("open_designs", [])
    require(pending and pending[0] == number, "out of sequence design")
    if item["state"] == "waiting":
        require(
            agent == item["peer"] and state in ("recommended", "rejected", "failed"),
            "independent peer required",
        )
        if state != "failed":
            review = evidence.get("review", {})
            require(
                review.get("decision") == ("build" if state == "recommended" else "reject")
                and review.get("test")
                and review.get("reason"),
                "missing independent test or decision",
            )
    else:
        require(
            item["state"] == "recommended"
            and agent == item["author"]
            and state in ("proposed", "duplicate", "unrealized", "failed"),
            "unapproved follow-up",
        )
    if state == "proposed":
        require(
            j.one(
                "SELECT id FROM experiments WHERE id=? AND owner=? AND state='proposed'",
                evidence.get("experiment"),
                agent,
            ),
            "missing executable proposal",
        )
    require(set(evidence) <= {"review", "experiment", "reason", "duplicate"}, "unexpected design evidence")
    item.update(state=state, updated=time.time(), **evidence)
    j.set(f"idea:{number}", item)
    if state != "recommended":
        j.set("open_designs", pending[1:])
    j.event(agent, "design_" + state, dict(design=number, **evidence))
    return item
