"""Recompute earlier local research contrasts, without admitting them to current trials."""

from __future__ import annotations

import csv
import math
from io import StringIO
from statistics import median

from .common import EXACT, REPO, digest, git, require, strict_loads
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


def diagnostic_notes(revision):
    """Extract aggregate, non-credit observations from the committed CPU studies only."""
    sources = {}

    def table(name):
        raw = git(REPO, "show", f"{revision}:bench/metalswarm/{name}.json", binary=True)
        sources[name] = digest(raw)
        result = strict_loads(raw)
        require(result.get("eligible") is False, "archival results cannot be campaign decisions")
        return result

    repaired = table("repair")
    require(
        repaired["repaired_replays"] == 400
        and repaired["distinct_policies"] == 270
        and repaired["training_launches"] == 0
        and repaired["mismatches_vs_frozen"] == 0,
        "missing replacement audit",
    )
    projection = table("repaired-attribution")["statistics"]
    width = table("repaired-width")["statistics"]
    joint = table("repaired-joint")["statistics"]
    occupancy = table("assignment")
    quality = table("additional-exports")["full_budget"]
    require(
        not occupancy["timed"] and [x["lanes"] for x in occupancy["views"]] == [4, 8, 12, 16],
        "width observations missing",
    )

    def finding(results, key):
        entry = results[key]
        ci = entry["median_interval"]
        require(
            entry["n"] == 8 and ci["unit"] == "historical policy" and ci["resamples"] == 20000,
            "wrong historical cohort",
        )
        return "inconclusive" if ci["low"] <= 0 <= ci["high"] else "faster" if ci["low"] > 0 else "slower"

    first, *_, last = occupancy["views"]
    widths = {w: finding(width, f"width{w}_saving_ms") for w in (8, 12, 16)}
    width_note = (
        "None of the comparisons of 8, 12 or 16 slots against 4 established a speed difference."
        if set(widths.values()) == {"inconclusive"}
        else "Compared with four slots, " + ", ".join(f"{n} was {v}" for n, v in widths.items()) + "."
    )
    notes = [
        f"Refilling completed lanes with the frozen physics object matched {repaired['distinct_policies']} distinct archived policies. Verify every ordered game again.",
        f"Sparse inputs with ordered projection were {finding(projection, 'sparse_ordered_ms')} than dense inputs. With runtime projection they were {finding(projection, 'sparse_runtime_ms')}. Test the interaction.",
        width_note,
        f"Two-lane fusion at four slots was {finding(joint, 'fusion_four_ms')}. Eight slots plus fusion was {finding(joint, 'combined_saving_ms')}.",
        f"Moving from 4 to 16 slots changed unused capacity from {first['unused_percent']:.1f}% to {last['unused_percent']:.1f}%. Fewer calls alone cannot establish a win.",
        f"{quality['policies'] - quality['successes']} of {quality['policies']} distinct local full-budget policies missed 700. Shorter games can make a weaker policy look faster.",
    ]
    return dict(
        sources=sources,
        notes=[dict(context="historical CPU only", finding=note, eligible=False) for note in notes],
    )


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
    diagnostics = diagnostic_notes(j.get("engine"))
    with j.tx():
        j.set("diagnostic_notes", diagnostics)
        j.set("prior_cpu", notes)
        j.event(
            "supervisor",
            "historical_context",
            dict(
                revision=EXACT,
                records=len(notes),
                diagnostics=digest(diagnostics),
                timing_credit=False,
                agent_credit=False,
            ),
        )


def previous_lessons(j, agent):
    """Only summaries enter the prompt. No training seed lists or model parameters."""
    findings = j.get("diagnostic_notes", {}).get("notes", [])
    if agent["family"] == "sample":
        return findings[-1:]
    if agent["family"] not in ("cpu", "coord", "review"):
        return []
    prior = j.get("prior_cpu", [])
    if not prior:
        return []
    offset = int(agent["id"].split("-")[-1]) - 1 + agent["decisions"]
    context = [findings[offset % len(findings)]] if findings else []
    return context + [prior[(offset + k) % len(prior)] for k in range(min(3 - len(context), len(prior)))]
