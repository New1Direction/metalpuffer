"""Reproducible vector figures in the original units. Requires no plotting runtime."""

from __future__ import annotations

import argparse
import csv
from html import escape
import math
from pathlib import Path
from statistics import median
from common import read

INK = "#142939"
MUTED = "#435e70"
LINE = "#d4dfe4"
PALE = "#f1f6f7"
COLOR = {"A": "#3656a8", "B": "#007762", "H": "#b74a0a"}
LABEL = {"A": "Matched · FP32", "B": "Native · 100M", "H": "Anchor · 55M"}
DASH = {"A": "", "B": "11 4", "H": "3 5"}
W, H = 1240, 770
X0, X1 = 102, 902
Y0, Y1 = 192, 627


def tick_step(maximum):
    if maximum <= 0:
        return 1
    scale = 10 ** math.floor(math.log10(maximum / 5.5))
    return next(
        k * scale
        for k in (1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10)
        if k * scale >= maximum / 6.6
    )


def axis(maximum):
    stride = tick_step(maximum)
    n = math.ceil(maximum / stride)
    return n * stride, [stride * i for i in range(n + 1)]


def show(x, fmt=".2f"):
    return format(x, fmt) if x is not None else "unreached"


def ci(interval, fmt=".1f"):
    return "–".join(show(v, fmt) for v in interval)


class SVG:
    def __init__(self, index, engine, title, subtitle, desc):
        self.device = (
            "MetalPuffer on M4" if engine == "metal" else "PufferLib on RTX 5090"
        )
        self.data = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
            f'viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">',
            f'<title id="t">{escape(title + " · " + self.device)}</title><desc id="d">{escape(desc)}</desc>',
            '<style>text{font-family:"Helvetica Neue",Arial,sans-serif;font-variant-numeric:tabular-nums}'
            ".k{font-weight:700;letter-spacing:1.7px}</style>",
        ]
        self.rect(0, 0, W, H, "#ffffff")
        self.text(56, 42, f"BREAKOUT   /   {self.device.upper()}", 16, MUTED, klass="k")
        self.text(1182, 42, f"FIG.  {index:02d}", 16, MUTED, "end", klass="k")
        self.text(55, 92, title, 38, INK, weight=700)
        self.text(56, 129, subtitle, 20, MUTED)
        self.line(56, 150, 1184, 150, LINE)
        self.line(56, 686, 1184, 686, LINE)

    def rect(self, x, y, w, h, c):
        self.data.append(
            f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="{c}"/>'
        )

    def text(
        self, x, y, value, size=17, color=INK, anchor="start", weight=400, klass=""
    ):
        self.data.append(
            f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{weight}" class="{klass}" fill="{color}">{escape(str(value))}</text>'
        )

    def line(self, x, y, a, b, color=LINE, width=1, dash=""):
        self.data.append(
            f'<line x1="{x:g}" y1="{y:g}" x2="{a:g}" y2="{b:g}" stroke="{color}" '
            f'stroke-width="{width:g}" stroke-dasharray="{dash or "none"}"/>'
        )

    def circle(self, x, y, r, color, stroke="white", opacity=1):
        self.data.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}" '
            f'stroke="{stroke}" opacity="{opacity}" stroke-width="1.15"/>'
        )

    def marker(self, x, y, k, r=5):
        if k == "H":
            self.path(
                [
                    (x, y - r * 1.25),
                    (x + r * 1.25, y),
                    (x, y + r * 1.25),
                    (x - r * 1.25, y),
                ],
                "white",
                1,
                COLOR[k],
                close=True,
            )
        elif k == "A":
            self.rect(x - r, y - r, r * 2, r * 2, "white")
            self.rect(x - r + 0.6, y - r + 0.6, r * 2 - 1.2, r * 2 - 1.2, COLOR[k])
        else:
            self.circle(x, y, r, COLOR[k])

    def path(self, pts, stroke, width=1, fill="none", opacity=1, dash="", close=False):
        if not pts:
            return
        commands = (
            "M"
            + " L".join(f"{x:.2f} {y:.2f}" for x, y in pts)
            + (" Z" if close else "")
        )
        self.data.append(
            f'<path d="{commands}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" '
            f'stroke-linecap="round" stroke-linejoin="round" opacity="{opacity}" '
            f'stroke-dasharray="{dash or "none"}"/>'
        )

    def finish(self, folder, filename, note, detail):
        self.text(56, 718, note, 16, MUTED)
        self.text(56, 745, detail, 16, MUTED)
        self.data.append("</svg>")
        (folder / (filename + ".svg")).write_text("\n".join(self.data) + "\n")

    def plot(self, xmax, xticks, xlabel, ymax, yticks, ylabel, ysuffix=""):
        def x(t):
            return X0 + (X1 - X0) * t / xmax
        def y(t):
            return Y1 - (Y1 - Y0) * t / ymax
        for v in yticks:
            self.line(X0, y(v), X1, y(v), LINE if v else MUTED)
            self.text(X0 - 14, y(v) + 6, format(v, "g") + ysuffix, 16, MUTED, "end")
        self.text(56, 177, ylabel, 16, MUTED, weight=600)
        for v in xticks:
            self.line(x(v), Y1, x(v), Y1 + 5, MUTED)
            self.text(x(v), Y1 + 26, format(v, "g"), 16, MUTED, "middle")
        self.text((X0 + X1) / 2, 677, xlabel, 17, MUTED, "middle", 500)
        return x, y

    def legend(self, heading, rows):
        self.rect(937, 177, 260, 463, PALE)
        self.text(960, 208, heading, 14, MUTED, klass="k")
        for i, (k, value, note) in enumerate(rows):
            y = 249 + i * 133
            if i:
                self.line(958, y - 31, 1175, y - 31, LINE)
            self.line(961, y - 5, 993, y - 5, COLOR[k], 3, DASH[k])
            self.marker(977, y - 5, k, 5)
            self.text(1007, y, LABEL[k], 17, INK, weight=600)
            self.text(960, y + 41, value, 29, COLOR[k], weight=700)
            self.text(960, y + 70, note, 15, MUTED)


def chart_curve(engine, section, folder, key):
    title, xaxis, index, name = {
        "train_s": (
            "Score versus training time",
            "Synchronized training time (s)",
            1,
            "score_time",
        ),
        "steps": (
            "Score versus environment steps",
            "Environment transitions (millions)",
            2,
            "score_steps",
        ),
        "verified_s": (
            "Score versus time to verification",
            "Launch through CPU verification (s)",
            8,
            "score_end_to_end",
        ),
    }[key]
    data = section["confirm"]
    svg = SVG(
        index,
        engine,
        title,
        "Mean raw game score by checkpoint. Bands show 95% bootstrap intervals across training seeds.",
        "Points represent checkpoint means, with actual step counts or median elapsed time. No time interpolation of hits.",
    )

    def domain(d):
        return d[key] / 1e6 if key == "steps" else d[key]

    xmax, xticks = axis(max(domain(d) for a in data.values() for d in a["curve"]))
    if key == "steps":
        xmax, xticks = 100, [0, 20, 40, 60, 80, 100]
    x, y = svg.plot(xmax, xticks, xaxis, 864, [0, 200, 400, 600, 800, 864], "Raw score")
    svg.line(X0, y(700), X1, y(700), MUTED, 1.35, "5 5")
    svg.text(X1 - 6, y(700) + 19, "700 target", 15, MUTED, "end")
    rows = []
    for k in "ABH":
        arr = data[k]["curve"]
        band = [(x(domain(d)), y(d["score"]["mean_ci"][0])) for d in arr]
        band += [(x(domain(d)), y(d["score"]["mean_ci"][1])) for d in reversed(arr)]
        svg.path(band, "none", 0, COLOR[k], 0.17, close=True)
    for k in "ABH":
        arr = data[k]["curve"]
        pts = [(x(domain(d)), y(d["score"]["mean"])) for d in arr]
        svg.path(pts, COLOR[k], 3.2, dash=DASH[k])
        for a, b in pts:
            svg.marker(a, b, k, 3.8)
        final = data[k]["metrics"]["final_score"]
        rows.append(
            (
                k,
                show(final["mean"], ".1f"),
                ci(final["mean_ci"]) + "  ·  n=" + str(final["n"]),
            )
        )
    svg.legend("FINAL MEAN  /  95% CI", rows)
    timing = (
        "Wall time includes startup, checkpoint writes, exports and all CPU evaluations."
        if key == "verified_s"
        else "Time excludes setup and verification. A step executes three frames."
        if key == "train_s"
        else "Each point is the last whole rollout by its budget. One agent step executes three frames."
    )
    svg.finish(
        folder,
        name,
        timing,
        "Intermediate checks use 128 episodes. Each final uses 1,024. Connecting lines guide the eye only.",
    )


def chart_km(engine, section, folder, trials):
    data = section["confirm"]
    fig = SVG(
        4,
        engine,
        "Time to an independently scored 700",
        "Kaplan–Meier estimate of the share reaching 700. Vertical ticks mark right-censoring.",
        "First checkpoint with mean raw game score at least 700. Each observation is one training seed.",
    )
    xmax, xticks = axis(max(x["train_s_700_or_censor"] for x in trials))
    x, y = fig.plot(
        xmax,
        xticks,
        "Synchronized training time (s)",
        100,
        [0, 20, 40, 60, 80, 100],
        "Share of seeds reaching 700",
        "%",
    )
    legend = []
    for k in "ABH":
        a = data[k]["thresholds"]["700"]["train_s"]
        events = a["survival"]
        obs = [row for row in trials if row["arm"] == k]
        pts = [(x(0), y(0))]
        for t, s, *_ in events:
            pts.extend([(x(t), pts[-1][1]), (x(t), y(100 * (1 - s)))])
        pts.append((x(max(q["train_s_700_or_censor"] for q in obs)), pts[-1][1]))
        fig.path(pts, COLOR[k], 3.5, dash=DASH[k])
        for q in obs:
            if q["hit_700"]:
                continue
            t = q["train_s_700_or_censor"]
            p = max([0] + [100 * (1 - s) for v, s, *_ in events if v <= t + 1e-9])
            fig.line(x(t), y(p) - 6, x(t), y(p) + 6, COLOR[k], 1.8)
        m = a["km"]["median"]
        legend.append(
            (
                k,
                show(m) + " s" if m is not None else "Unreached",
                f"{a['success']['k']} of {a['success']['n']} reached 700",
            )
        )
    fig.legend("KM MEDIAN", legend)
    fig.finish(
        folder,
        "time_to_700",
        "Event time is the first qualifying checkpoint. A terminal miss is censored at the last valid checkpoint.",
        "The 55M and 100M schedules have different follow-up limits. A threshold crossing can precede a lower final score.",
    )


def chart_reliability(engine, section, folder):
    data = section["confirm"]
    fig = SVG(
        5,
        engine,
        "Learning reliability",
        "Fraction reaching each score by the end of its schedule. Lines show 95% Wilson intervals.",
        "Rows display threshold hit counts and confidence intervals across all scheduled confirmation seeds.",
    )
    x0, x1 = 258, 1004

    def x(p):
        return x0 + p * (x1 - x0)

    for j in range(6):
        fig.line(x(j / 5), 207, x(j / 5), 651, LINE)
        fig.text(x(j / 5), 191, str(j * 20) + "%", 16, MUTED, "middle")
    fig.text(62, 191, "Target", 17, MUTED, weight=600)
    fig.text(1120, 191, "Hits / seeds", 17, MUTED, "middle", 600)
    for i, v in enumerate([100, 300, 500, 700, 800]):
        base = 248 + i * 88
        if i:
            fig.line(58, base - 44, 1183, base - 44, LINE)
        fig.text(61, base + 8, v, 23, INK, weight=700)
        for j, k in enumerate("ABH"):
            a = data[k]["thresholds"][str(v)]["train_s"]["success"]
            lo, hi = a["ci"]
            yy = base + (j - 1) * 23
            fig.text(149, yy + 5, LABEL[k].split(" · ")[0], 16, COLOR[k], weight=600)
            fig.line(x(lo), yy, x(hi), yy, COLOR[k], 2.6)
            for p in (lo, hi):
                fig.line(x(p), yy - 4, x(p), yy + 4, COLOR[k], 1.5)
            fig.marker(x(a["rate"]), yy, k, 5.7)
            fig.text(1120, yy + 5, f"{a['k']} / {a['n']}", 16, COLOR[k], "middle", 600)
    fig.finish(
        folder,
        "reliability",
        "Matched and native run to the 100M ceiling. The anchor uses the 55M schedule. All scheduled seeds count.",
        "A hit at any scheduled checkpoint counts here. Final-score distributions are reported separately.",
    )


def swarm(points, radius, limit):
    """Place every seed, keeping its x coordinate exact."""
    placed = []
    for x in sorted(points):
        candidates = [0] + [
            side * level * radius * 1.8 for level in range(1, 20) for side in (1, -1)
        ]
        allowed = [u for u in candidates if abs(u) <= limit]

        def clearance(dy):
            return min(((x - a) ** 2 + (dy - b) ** 2 for a, b in placed), default=1e6)

        y = next((dy for dy in allowed if clearance(dy) >= (radius * 1.85) ** 2), None)
        if y is None:
            y = max(allowed, key=clearance)
        placed.append((x, y))
    return placed


def chart_dots(engine, section, folder, trials, metric):
    if metric == "steady_sps":
        title = "Sustained training throughput"
        subtitle = "Steady training rate after seven rollouts. Each dot represents a fresh process."
        name, unit, num = "throughput", "Million agent steps per second", 3
        divisor = 1e6
        phases = ["confirm", "thermal"]
        note = "Confirmation pauses for CPU verification at fixed steps. Sustained blocks launch ten trainers back to back."
        detail = "The active clock excludes checkpoint pauses. The bar is the 95% bootstrap interval for the median."
    elif metric == "J_per_M":
        scope = "M4 system sensor" if engine == "metal" else "NVIDIA board sensor"
        title = "Energy per million transitions"
        subtitle = (
            scope + " during sustained training. Lower values use less measured energy."
        )
        name, unit, num = "energy", "Joules per million agent steps", 6
        divisor = 1
        phases = ["thermal"]
        note = (
            "PSTR is an uncalibrated aggregate sensor. Multiple samples can repeat the same reading."
            if engine == "metal"
            else "Board-only telemetry from nvidia-smi excludes host CPU and system power."
        )
        detail = "Lines show 95% bootstrap intervals for the median. Sensor scope and refresh uncertainty are not included."
    else:
        title = "Final independent score"
        subtitle = "One dot per training seed, each the mean of 1,024 CPU episodes. Maximum game score is 864."
        name, unit, num = "final_scores", "Final raw game score", 7
        divisor = 1
        phases = ["confirm"]
        note = "Points retain their exact horizontal position. Lines show 95% bootstrap intervals for the median."
        detail = "Final truncations count at the score recorded at the cap. Intermediate scores are excluded."
    fig = SVG(num, engine, title, subtitle, note)
    series = [(k, p) for k in "ABH" for p in phases]
    valid = [
        row[metric] / divisor
        for row in trials
        if row["phase"] in phases and row.get(metric) is not None
    ]
    if not valid:
        return
    maximum, ticks = axis(max(valid))
    if metric == "final_score":
        maximum, ticks = 864, [0, 200, 400, 600, 700, 800, 864]

    def x(v):
        return 272 + 660 * v / maximum

    fig.text(58, 183, "Configuration", 17, MUTED, weight=600)
    fig.text(1086, 183, "Median  [95% CI]", 17, MUTED, "middle", 600)
    for t in ticks:
        fig.line(x(t), 205, x(t), 624, LINE, 1)
        fig.text(x(t), 648, format(t, "g"), 16, MUTED, "middle")
    fig.text(600, 677, unit, 17, MUTED, "middle", 500)
    if metric == "final_score":
        fig.line(x(700), 202, x(700), 625, MUTED, 1.8, "6 5")
    gap = 419 / len(series)
    for i, (k, p) in enumerate(series):
        center = 206 + (i + 0.5) * gap
        if i and i % len(phases) == 0:
            fig.line(58, center - gap / 2, 1183, center - gap / 2, LINE)
        label = LABEL[k]
        val = section[p][k]["metrics"].get(metric)
        fig.text(58, center - 3, label, 18, COLOR[k], weight=650)
        if not val:
            fig.text(1086, center + 4, "Unavailable", 17, MUTED, "middle")
            continue
        n = val["n"]
        cohort = "Confirmation" if p == "confirm" else "Sustained"
        fig.text(58, center + 19, f"{cohort}  ·  n={n}", 15, MUTED)
        lo, hi = (v / divisor for v in val["median_ci"])
        fmt = ".1f" if metric == "final_score" else ".2f"
        fig.text(
            1086, center - 3, show(val["median"] / divisor, fmt), 22, INK, "middle", 700
        )
        fig.text(1086, center + 19, "[" + ci([lo, hi], fmt) + "]", 16, MUTED, "middle")
        vals = [
            x(row[metric] / divisor)
            for row in trials
            if row["phase"] == p and row["arm"] == k and row.get(metric) is not None
        ]
        for a, b in swarm(vals, 3.7, gap * 0.28):
            fig.circle(a, center - 7 + b, 3.8, COLOR[k], opacity=0.77)
        y = center + 0.31 * gap
        fig.line(x(lo), y, x(hi), y, INK, 2.75)
        for v in (lo, hi):
            fig.line(x(v), y - 4, x(v), y + 4, INK, 1.5)
        fig.marker(x(val["median"] / divisor), y, k, 5.5)
    fig.finish(folder, name, note, detail)


def chart_sequence(engine, section, folder):
    lines = section["thermal"]
    fig = SVG(
        9,
        engine,
        "Throughput across consecutive runs",
        "Ten independent starts per workload, without evaluation or cooldown between runs.",
        "Rates are indexed to the median of each configuration’s first three runs.",
    )
    rel = {}
    for k in "ABH":
        values = lines[k]["steady_series"]
        if any(v is None for v in values):
            return
        base = median(values[:3])
        rel[k] = [100 * (x / base - 1) for x in values]
    amplitude = max(2, *(abs(x) for v in rel.values() for x in v))
    stride = tick_step(amplitude * 2)
    top = math.ceil(amplitude / stride) * stride

    def xx(t):
        return X0 + (X1 - X0) * (t - 1) / 9

    def yy(s):
        return Y0 + (Y1 - Y0) * (top - s) / (2 * top)

    fig.text(58, 177, "Change from first three runs (%)", 16, MUTED, weight=600)
    for i in range(-round(top / stride), round(top / stride) + 1):
        v = i * stride
        fig.line(X0, yy(v), X1, yy(v), MUTED if i == 0 else LINE, 1.3 if i == 0 else 1)
        fig.text(X0 - 12, yy(v) + 6, f"{v:g}", 16, MUTED, "end")
    for i in range(1, 11):
        fig.text(xx(i), 656, i, 16, MUTED, "middle")
    fig.text((X0 + X1) / 2, 678, "Run in block", 17, MUTED, "middle")
    legend = []
    for k, ys in rel.items():
        pts = [(xx(i + 1), yy(v)) for i, v in enumerate(ys)]
        fig.path(pts, COLOR[k], 3, dash=DASH[k])
        for a, b in pts:
            fig.marker(a, b, k, 5)
        rate = median(lines[k]["steady_series"][:3]) / 1e6
        legend.append(
            (
                k,
                f"{100 * (lines[k]['last3_over_first3'] - 1):+.1f}%",
                f"First three  {rate:.2f} M/s",
            )
        )
    fig.legend("LAST 3  VS  FIRST 3", legend)
    fig.finish(
        folder,
        "sustained",
        "Each line is normalized to its own first three runs. The side labels compare the last three and first three medians.",
        "A change in throughput alone does not identify thermal throttling. Sensor readings are in the raw records.",
    )


def render(report, runs, folder):
    folder.mkdir(exist_ok=True, parents=True)
    engines = [k for k in ("metal", "cuda") if k in report]
    for engine in engines:
        dest = folder / engine if len(engines) > 1 else folder
        dest.mkdir(exist_ok=True, parents=True)
        trials = [x for x in runs if x["engine"] == engine]
        section = report[engine]
        for key in ("train_s", "steps", "verified_s"):
            if all(
                section["confirm"][k]["curve"] and section["confirm"][k]["complete"]
                for k in "ABH"
            ):
                chart_curve(engine, section, dest, key)
        for field in ("steady_sps", "J_per_M", "final_score"):
            chart_dots(engine, section, dest, trials, field)
        chart_km(engine, section, dest, [x for x in trials if x["phase"] == "confirm"])
        chart_reliability(engine, section, dest)
        chart_sequence(engine, section, dest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("derived", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    with (a.derived / "runs.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["hit_700"] = row["hit_700"] == "True"
        for col in ("steady_sps", "J_per_M", "final_score", "train_s_700_or_censor"):
            row[col] = float(row[col]) if row.get(col) else None
    render(read(a.derived / "summary.json"), rows, a.out)
