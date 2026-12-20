"""Generate publication tables from the structured estimates without rounding inputs."""

from __future__ import annotations
from pathlib import Path
from statistics import median

from common import MANIFESTS, read
from design import P


def fmt(x, spec=".3f"):
    return "—" if x is None else format(x, spec)


def km(data, spec=".3f"):
    vals = data["km"]
    return " ".join(
        (
            fmt(vals["median"], spec),
            "[" + fmt(vals["lo"], spec) + ", " + fmt(vals["hi"], spec) + "]",
        )
    )


def pct(rate):
    return f"{rate['k']}/{rate['n']} [{100 * rate['ci'][0]:.1f}, {100 * rate['ci'][1]:.1f}]"


def ci(row, key, scale=1.0, spec=".3f"):
    if not row.get("n"):
        return "—"
    a, b = row[key + "_ci"]
    return (
        fmt(row[key] / scale, spec)
        + " ["
        + fmt(a / scale, spec)
        + ", "
        + fmt(b / scale, spec)
        + "]"
    )


def md_table(lines, headers, data):
    def add(row):
        assert len(row) == len(headers)
        lines.append("| " + " | ".join([str(x) for x in row]) + " |")

    add(headers)
    add(["---"] + ["---:"] * (len(headers) - 1))
    for row in data:
        add(row)
    lines.append("")


def table(report, engine):
    record = report[engine]
    c = record["confirm"]
    t = record["thermal"]
    title = "MetalPuffer on M4" if engine == "metal" else "PufferLib on RTX 5090"
    lines = [
        "# " + title + " · Statistical tables",
        "",
        "All estimates are conditional on this host and protocol. A is the matched workload, B is the tuning selection and H is the shorter fixed schedule. A dash indicates unavailable data or an unreached limit. These are single-system estimates.",
        "",
        "## First verified threshold crossings",
        "",
        "Times are in seconds. The first clock includes synchronized training. The second starts at process launch and includes saving, exporting and scoring all required checkpoints up through the hit. Both use the same checkpoint scores. Steps count consumed decisions. Each entry is a Kaplan–Meier median with a 95% confidence interval. The inherited log-log Greenwood band is undefined at zero survival. An upper limit can therefore be missing if all remaining observations hit at one tied step. The hits column includes a Wilson 95% interval in percent.",
        "",
    ]
    rows = []
    for arm in "ABH":
        for target in P["thresholds"]:
            x = c[arm]["thresholds"][str(target)]
            rows.append(
                [
                    arm,
                    target,
                    pct(x["train_s"]["success"]),
                    km(x["train_s"]),
                    km(x["verified_s"]),
                    km(x["steps"], ",.0f"),
                ]
            )
    md_table(
        lines,
        [
            "Arm",
            "Target",
            "Hits [95%]",
            "Training [95%]",
            "Through verification [95%]",
            "Steps [95%]",
        ],
        rows,
    )
    lines += [
        "## Training logs only",
        "",
        "Native log crossings use each trainer’s own logging cadence. These are descriptive diagnostics. They cannot substitute for checkpoint scores or a wall-clock receipt.",
        "",
    ]
    rows = []
    for arm in "ABH":
        for target in P["thresholds"]:
            x = c[arm]["training_log"][str(target)]
            rows.append([arm, target, pct(x["success"]), km(x)])
    md_table(
        lines,
        ["Arm", "Target", "Hits [95%]", "Training log time in seconds [95%]"],
        rows,
    )
    lines += [
        "## Training-seed distributions",
        "",
        "SD is the sample standard deviation. P90 and P95 use linear interpolation. Mean and ordinary median intervals use 20,000 percentile bootstrap draws across seeds. The Kaplan–Meier table above is primary. Ordinary medians average the two center observations at even sample sizes. Target distributions appear here only with complete follow-up and 100% hits.",
        "",
    ]
    rows = []

    def dist(name, arm, metric, scale=1):
        if not metric.get("n"):
            return
        x = metric
        rows.append(
            [
                name,
                arm,
                x["n"],
                ci(x, "mean", scale),
                ci(x, "median", scale),
                *(
                    fmt(x[f] / scale if x[f] is not None else None)
                    for f in ("sd", "p90", "p95")
                ),
            ]
        )

    for name, key, s, where in (
        ("Raw final score", "final_score", 1, c),
        ("Last training log score", "train_log_score", 1, c),
        ("Final score / 864", "score_over_864", 1, c),
        ("Active training, s", "active_s", 1, c),
        ("Fresh process, s", "cold_s", 1, c),
        ("All rollouts, M steps/s", "sps", 1e6, c),
        ("Steady, M steps/s", "steady_sps", 1e6, c),
        ("Sustained, M steps/s", "steady_sps", 1e6, t),
        ("Sustained final score", "final_score", 1, t),
        ("Launch to 700, J", "to_700_J", 1, c),
        ("Sustained, J/M", "J_per_M", 1, t),
    ):
        for arm in "ABH":
            dist(name, arm, where[arm]["metrics"].get(key, {}), s)
    for name, key, s in (
        ("Training to 700, s", "train_s", 1),
        ("Verified 700, s", "verified_s", 1),
        ("To 700, M steps", "steps", 1e6),
    ):
        for arm in "ABH":
            x = c[arm]["thresholds"]["700"][key]
            if x["success"]["k"] == x["success"]["n"]:
                dist(name, arm, x["event_only_secondary"], s)
    md_table(
        lines,
        ["Metric", "Arm", "n", "Mean [95%]", "Median [95%]", "SD", "P90", "P95"],
        rows,
    )
    lines += [
        "## Matched step ceilings",
        "",
        "Every point is the most recent complete rollout available by the stated ceiling. Entries show mean raw scores with pointwise 95% bootstrap intervals across available training seeds. H ends at 55M. At 55M A and B use 128 games per policy and H uses 1,024. The schedules differ.",
        "",
    ]
    lookup = {arm: {p["budget"]: p for p in c[arm]["curve"]} for arm in "ABH"}
    rows = []
    for ceiling in P["cadence"]:
        x = [lookup[a].get(ceiling) for a in "ABH"]
        steps = ceiling // P["batch"] * P["batch"]
        rows.append(
            [
                f"{ceiling // 1000000}M",
                fmt(steps, ",d"),
                *(
                    ci(z["score"], "mean", 1, ".2f") + f" · {z['n']}" if z else "—"
                    for z in x
                ),
            ]
        )
    md_table(
        lines, ["Ceiling", "Steps", "A [95%] · n", "B [95%] · n", "H [95%] · n"], rows
    )
    lines += [
        "## Elapsed time by phase",
        "",
        "Columns show per-run medians in seconds. Components need not sum to the median total. The active clock includes the worker fence. Confirmation pauses include writes, export and evaluation. In sustained runs, export and scoring occur after each ten-process block. Both are outside those process clocks.",
        "",
    ]
    rows = []
    for field, title in (
        ("launch_s", "Launch to main"),
        ("init_s", "Main to initialization fence"),
        ("startup_s", "Launch to initialization fence"),
        ("active_s", "Active training"),
        ("cpu_fence_s", "Of which waiting for CPU worker"),
        ("checkpoint_s", "Checkpoint writes"),
        ("pause_s", "Host pauses"),
        ("export_s", "Policy export"),
        ("eval_s", "CPU evaluation"),
        ("teardown_s", "Final resume to exit"),
        ("cold_s", "Launch to exit"),
    ):
        rows.append(
            [
                title,
                *(
                    fmt(group[a]["metrics"].get(field, {}).get("median"), ".5f")
                    for group in (c, t)
                    for a in "ABH"
                ),
            ]
        )
    md_table(
        lines,
        ["Component", "A", "B", "H", "A sustained", "B sustained", "H sustained"],
        rows,
    )
    lines += [
        "## Resource coverage",
        "",
        (
            "Apple PSTR system telemetry. Energy includes background activity. Readings can repeat for about one second. "
            if engine == "metal"
            else "NVIDIA board telemetry. Host CPU power is outside these readings. "
        )
        + "These values use different physical boundaries on different systems. The ten-run columns summarize training without evaluation pauses. Joules to 700 use the confirmation process through the CPU receipt and include every earlier evaluation.",
        "",
    ]
    rows = []
    for a in "ABH":
        m = t[a]["metrics"]

        def value(key, stat="median", spec=".2f"):
            return fmt(m.get(key, {}).get(stat), spec)

        j = c[a]["metrics"].get("to_700_J", {})
        rows.append(
            [
                a,
                value("active_avg_W", "mean"),
                value("active_peak_W", "maximum"),
                value("launch_J", "mean"),
                value("J_per_M"),
                fmt(j.get("median"), ".1f"),
                j.get("n", 0),
                t[a].get("median_sensor_changes", "—"),
            ]
        )
    md_table(
        lines,
        [
            "Arm",
            "Mean active W",
            "Peak sampled W",
            "Mean process J",
            "Median active J/M",
            "Median J to 700",
            "J to 700 n",
            "Median sensor changes",
        ],
        rows,
    )
    rows = []
    for a in "ABH":
        section = t[a]
        gaps = section.get("interprocess_gaps_s", [])
        rows.append(
            [
                a,
                section["complete"],
                fmt(
                    100 * (section["last3_over_first3"] - 1)
                    if "last3_over_first3" in section
                    else None,
                    "+.2f",
                ),
                fmt(median(gaps) * 1000 if gaps else None, ".2f"),
                fmt(section.get("peak_thermal_state"), ".0f"),
                fmt(section["metrics"].get("max_temp_c", {}).get("maximum"), ".1f"),
            ]
        )
    md_table(
        lines,
        [
            "Arm",
            "Finished",
            "Last vs first three medians, %",
            "Median process gap, ms",
            "Max OS thermal state",
            "Peak GPU °C",
        ],
        rows,
    )
    rows = []
    for a in "ABH":
        m = c[a]["metrics"]

        def memory(field, stat):
            v = m.get(field, {}).get(stat)
            return fmt(v / 2**20 if v else None, ".2f")

        rows.append(
            [
                a,
                memory("rss_bytes", "median"),
                memory("rss_bytes", "maximum"),
                memory("footprint_bytes", "median"),
                memory("footprint_bytes", "maximum"),
                fmt(m.get("memory_used_mib", {}).get("maximum"), ".1f"),
            ]
        )
    md_table(
        lines,
        [
            "Arm",
            "Median peak RSS, MiB",
            "Max RSS, MiB",
            "Median peak footprint, MiB",
            "Max footprint, MiB",
            "Max board memory, MiB",
        ],
        rows,
    )
    if engine == "metal":
        usd = read(MANIFESTS / "measurement_notes.json")["prices"][0]["price"]
        lines += [
            "Using the complete computer’s $"
            + str(usd)
            + " launch price, median sustained agent steps/s per US dollar are "
            + ", ".join(
                a + " " + fmt(t[a]["metrics"]["steady_sps"]["median"] / usd, ",.0f")
                for a in "ABH"
                if "steady_sps" in t[a]["metrics"]
            )
            + ". The card-only price provides no comparable system denominator.",
            "",
        ]
    return "\n".join(lines).rstrip() + "\n"


def write(report, folder: Path):
    for engine in ("metal", "cuda"):
        if engine in report:
            (folder / (engine + "_tables.md")).write_text(table(report, engine))


if __name__ == "__main__":
    import sys

    base = Path(sys.argv[1])
    write(read(base / "summary.json"), base)
