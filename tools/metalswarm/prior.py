"""Recompute earlier local research contrasts, without admitting them to current trials."""

from __future__ import annotations

import csv
import math
from io import StringIO
from statistics import median

from .common import EXACT, REPO, digest, git, require
from .statistics import paired_bootstrap

NAMES = (
    "Direct CPU environment dispatch",
    "Vectorized brick observations",
    "Shared output rows",
    "Reuse setup per process",
    "Refill completed lanes",
    "Update binary observations only on mask changes",
    "Logits-only wrapper",
    "Sparse encoder with ordered sums",
    "Reuse unchanged encoder chains within one game",
    "Sixteen-lane SME projection",
    "Limit projection unrolling",
    "Open-space collision specialization",
    "Process scheduling request",
    "Fully unroll the sparse chains",
)
REVERTED = {7, 10, 12, 14}


def earlier_cpu():
    raw = git(REPO, "show", f"{EXACT}:bench/verification/evidence/pairs.csv", binary=True)
    rows = list(csv.DictReader(StringIO(raw.decode())))
    require(len(rows) == 260, "historical pair count")
    table = []
    control = 0
    seeds = set()
    for trial, name in enumerate(NAMES, 1):
        data = [r for r in rows if int(r["trial"]) == trial]
        result = dict(trial=trial, control=control, description=name)
        if trial == 13:
            require(not data, "failed corpus should have no training pairs")
            table.append(
                result
                | dict(
                    outcome="failed identity gate",
                    pairs=0,
                    reason="No output in 41 eligibility cases after a denied scheduling request",
                )
            )
            continue
        require(len(data) == 20 and sum(x["arm"] == "a" for x in data[::2]) == 5, "historical order")
        before, after = [], []
        for one, two in zip(data[::2], data[1::2], strict=True):
            a, b = sorted((one, two), key=lambda x: x["arm"])
            require(
                (a["arm"], b["arm"]) == ("a", "b") and int(a["control"]) == int(b["control"]) == control,
                "wrong comparison",
            )
            require(
                all(
                    a[k] == b[k]
                    for k in ("seed", "raw_score", "policy_sha256", "episodes_sha256", "decisions")
                ),
                "historical data not paired",
            )
            require(a["seed"] not in seeds, "repeated historical seed")
            seeds.add(a["seed"])
            for row, arm in ((a, before), (b, after)):
                arm.append(
                    dict(
                        wall_ms=float(row["launch_to_score_ms"]),
                        score=float(row["raw_score"]),
                        cpu_ms=float(row["verification_ms"]),
                    )
                )
        delta = [x["cpu_ms"] - y["cpu_ms"] for x, y in zip(before, after, strict=True)]
        estimate = median(delta)
        noise = 1.4826 * median(abs(x - estimate) for x in delta) * 1.2533 / math.sqrt(len(delta))
        pre, post = [median(r["cpu_ms"] for r in arm) for arm in (before, after)]
        keep = pre > post and estimate > noise
        require(keep == (trial not in REVERTED), "prior study rule disagrees")
        boot = paired_bootstrap(before, after)
        table.append(
            result
            | dict(
                outcome="kept" if keep else "reverted",
                pairs=10,
                verification_a_ms=pre,
                verification_b_ms=post,
                verification_paired_saving_ms=estimate,
                old_noise_cutoff_ms=noise,
                verification_faster=sum(x > 0 for x in delta),
                wall_paired_saving_ms=boot["median_saving_ms"],
                descriptive_wall_lower95_ms=boot["lower95_saving_ms"],
                minimum_score=min(r["score"] for r in after),
                all_700=all(r["score"] >= 700 for r in after),
                reason="met historical rule"
                if keep
                else "median did not improve"
                if pre <= post
                else "within historical noise",
            )
        )
        if keep:
            control = trial
    require(control == 11 and len(seeds) == 130, "historical search result")
    return dict(
        revision=EXACT,
        pairs_sha256=digest(raw),
        paired_seeds=len(seeds),
        selected=control,
        kind="previous local CPU research, excluded from current decisions",
    ), table


def install_lessons(j):
    """Import only pinned, aggregate retrospectives after the fresh control is complete."""
    require(j.get("initial_baseline"), "controls must precede the search")
    if j.get("prior_cpu"):
        return
    table = git(REPO, "show", j.get("engine") + ":bench/metalswarm/prior-trials.csv")
    rows = list(csv.DictReader(StringIO(table)))
    require([int(r["trial"]) for r in rows] == list(range(1, 15)), "historical table incomplete")
    # Both arms of a historical pair can agree with each other and disagree
    # with the frozen reference. No speed estimate from that build is a prior.
    notes = [
        dict(
            old_experiment=r["description"],
            outcome="ineligible",
            reason="A different physics translation changed ordered episodes. Keep the frozen object and remeasure.",
        )
        for r in rows
    ]
    with j.tx():
        j.set("prior_cpu", notes)
        j.event(
            "supervisor",
            "historical_context",
            dict(revision=EXACT, records=len(notes), timing_credit=False, agent_credit=False),
        )


def previous_lessons(j, agent):
    """Only summaries enter the prompt. No training seed lists or model parameters."""
    if agent["family"] not in ("cpu", "coord", "review"):
        return []
    prior = j.get("prior_cpu", [])
    if not prior:
        return []
    offset = int(agent["id"].split("-")[-1]) - 1 + agent["decisions"]
    return [prior[(offset + k) % len(prior)] for k in range(min(3, len(prior)))]
