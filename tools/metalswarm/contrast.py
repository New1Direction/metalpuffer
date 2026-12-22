"""Preregistered CPU diagnostic blocks, always on historical exports.

Never select a configuration from the outcomes of a preceding block. Cohorts,
contrasts, estimates and order seeds are chosen before the first measurement.
Positive contrasts in milliseconds mean less wall time with the change enabled.
"""

from __future__ import annotations

from .common import require
from .recipes import PACKED, edit

STANDARD = "mechanisms"
WIDTH = "width"
JOINT = "joint"
STUDIES = (STANDARD, WIDTH, JOINT)
PROGRAM = "fuse2 qzh z h state qg g mix head"

ARMS = {
    "packed": PACKED,
    "dense": edit(PACKED, {"encoder": "dense"}),
    "generic": edit(PACKED, {"projection": "runtime"}),
    "both": edit(PACKED, {"encoder": "dense", "projection": "runtime"}),
}
VARIANTS = {
    STANDARD: ARMS,
    WIDTH: {f"width{n}": edit(PACKED, {"lanes": n}) for n in (4, 8, 12, 16)},
    JOINT: {
        "base": PACKED,
        "wide": edit(PACKED, {"lanes": 8}),
        "fused": edit(PACKED, {"projection": PROGRAM}),
        "combined": edit(PACKED, {"lanes": 8, "projection": PROGRAM}),
    },
}
OFFSET = {STANDARD: 0, WIDTH: 8, JOINT: 16}
RANDOM_SEED = {STANDARD: 391744, WIDTH: 428391, JOINT: 650591}
# Planning forecasts in ms. They do not influence arm order or inclusion.
FORECAST = {
    STANDARD: {"combined_ms": 20},
    WIDTH: {"width8_saving_ms": 15, "width12_saving_ms": 8, "width16_saving_ms": -8},
    JOINT: {"combined_saving_ms": 20, "width_effect_ms": 15, "fusion_effect_ms": 5},
}
RATIONALE = {
    STANDARD: "Sparse encoding and ordered projection may reduce evaluation time together.",
    WIDTH: "Wider batches may amortize the frozen 256-thread launch loop. Large batches may waste slots on the longest games.",
    JOINT: "Computing recurrent gates in two-lane tiles may reduce temporary traffic independently of wider batches.",
}


def precommit(name, count):
    require(name in STUDIES, "unknown comparison")
    require(
        type(count) is int and 4 <= count <= 28 and count % 4 == 0 and OFFSET[name] + count <= 30,
        "invalid block size",
    )
    if name != STANDARD:
        require(count == 8, "the additional studies use eight policies each")
    return dict(
        series=name,
        start=OFFSET[name],
        policies=count,
        order_rng=RANDOM_SEED[name],
        expected_ms=FORECAST[name],
        hypothesis=RATIONALE[name],
        risk="Reordering arithmetic or reusing an uncleared lane can change gameplay.",
        falsifier="Any mismatch disqualifies the scorer. Report zero-spanning intervals as inconclusive. These archival contrasts are exploratory.",
        exposure="One fresh CPU evaluation per condition and archived export. Every condition gets a separate outside-clock frozen reference audit.",
    )


def study_name(plan):
    """The original ablation predates the series field. Only its exact design qualifies."""
    meta = plan.get("design")
    name = STANDARD if meta is None else meta["series"]
    require(name in STUDIES and plan["arms"] == VARIANTS[name], "unregistered variant set")
    if meta is not None:
        expected = precommit(name, len(plan["schedule"]))
        if name == JOINT and plan.get("engine") == "e1fa68175ddf6dc5962f7d3e06dee51f6b19017b":
            # This sealed forecast predates the distinction between the last
            # arm's clock and the paired saving. The number is unchanged.
            prediction = expected["expected_ms"].copy()
            prediction["combined_ms"] = prediction.pop("combined_saving_ms")
            expected = expected | dict(expected_ms=prediction)
        require(meta == expected, "changed diagnostic preregistration")
    require(set(plan["builds"]) == set(VARIANTS[name]), "missing variant build")
    return name


def contrasts(row, series=STANDARD):
    require(series in STUDIES, "unknown contrast")
    a, b, c, d = (row[k + "_ms"] for k in VARIANTS[series])
    if series == WIDTH:
        return dict(width8_saving_ms=a - b, width12_saving_ms=a - c, width16_saving_ms=a - d)
    if series == JOINT:
        return dict(
            width_ordered_ms=a - b,
            width_fused_ms=c - d,
            fusion_four_ms=a - c,
            fusion_eight_ms=b - d,
            width_effect_ms=((a - b) + (c - d)) / 2,
            fusion_effect_ms=((a - c) + (b - d)) / 2,
            combined_saving_ms=a - d,
            interaction_ms=(a - b) - (c - d),
        )
    return dict(
        sparse_ordered_ms=b - a,
        sparse_runtime_ms=d - c,
        projection_sparse_ms=c - a,
        projection_dense_ms=d - b,
        mean_sparse_effect_ms=((b - a) + (d - c)) / 2,
        mean_projection_effect_ms=((c - a) + (d - b)) / 2,
        combined_ms=d - a,
        interaction_ms=(b - a) - (d - c),
    )
