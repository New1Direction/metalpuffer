"""Fit real decisions into a short local context without cutting JSON or hiding the review evidence."""

from __future__ import annotations

from copy import deepcopy
from statistics import median

from .common import Invalid


def short(item):
    """Keep all three recent experiments, with their measured outcomes and concise mechanisms."""
    if not item:
        return item
    record = {k: item[k] for k in ("id", "owner", "area", "state") if k in item}
    if item.get("hypothesis"):
        record["hypothesis"] = item["hypothesis"][:142]
    if item.get("result"):
        data = item["result"]
        record["result"] = {
            k: data[k] for k in ("saving_ms", "lower95_saving_ms", "quality", "passed") if k in data
        }
        if data.get("reason"):
            record["result"]["reason"] = data["reason"][:116]
    return record


def fit(context, payload, builder, limit):
    """The builder returns a prompt and an optional completion prefix.

    Remove redundant detail only in this model view. Launches, decisions and
    all raw data remain unchanged. Never remove the contract, assignment,
    recent trial identifiers, scope, or the findings on which a review turns.
    """
    ctx = deepcopy(context)
    data = deepcopy(payload)
    analysis = data.get("results", {})
    if analysis.get("attribution"):
        parts = analysis.pop("attribution")
        analysis["crossed_summary"] = dict(
            seeds=len(parts),
            same_weights=all(x["same_weights"] for x in parts),
            medians={
                k: round(median(x[k] for x in parts), 5)
                for k in parts[0]
                if k not in ("seed", "same_weights")
            },
        )
    for stage in range(5):
        prompt, prefix = builder(ctx, data)
        if len((prompt + prefix).encode()) <= limit:
            if "tools" in data:
                # Scope checks must use precisely the source locations the author saw.
                for key in ("loop_sites", "algebra"):
                    payload["tools"][key] = data["tools"][key]
            return prompt, prefix
        if stage == 0:
            ctx["newest"] = [short(x) for x in ctx["newest"]]
            ctx["incumbent"] = short(ctx.get("incumbent"))
            ctx["memory"] = ctx.get("memory", [])[:2]
            ctx["historical_only"] = ctx.get("historical_only", [])[:1]
            for field in ("validated", "compatible_parents"):
                if field in data:
                    data[field] = [short(x) | dict(edits=x.get("edits", {})) for x in data[field]]
        elif stage == 1:
            ctx["memory"] = ctx["memory"][:1]
            ctx["historical_only"] = []
            data.pop("designs", None)
            if "compatible_parents" in data:
                data.pop("validated", None)
            elif "validated" in data:
                data["validated"] = data["validated"][:1]
            if "proposal" in data and "results" in data:
                data["proposal"].pop("result", None)
        elif stage == 2:
            if "tools" in data:
                for key in ("loop_sites", "algebra"):
                    data["tools"][key] = dict(list(data["tools"][key].items())[:1])
            ctx["memory"] = []
            ctx["incumbent"] = None
            if "profile" in data and "tools" in data:
                data.pop("profile")
        else:
            for x in ctx["newest"]:
                if "hypothesis" in x:
                    x["hypothesis"] = x["hypothesis"][:80]
            if "assigned_design" in data:
                original = data["assigned_design"]["original"]
                for field in ("risk", "falsifier", "hypothesis"):
                    original[field] = original[field][:150]
            if "validated" in data:
                data["validated"] = []
    raise Invalid("complete context will not fit the local model, no decision recorded")
