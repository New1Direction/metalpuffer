#!/usr/bin/env python3
"""The research dashboard. Every mark is drawn from a raw file in this checkout.

  dashboard.py build [--campaign DIR] [--out FILE]    write one self-contained page
  dashboard.py serve [--campaign DIR] [--port N]      the same page, rebuilt on every load, on localhost

The same files give the same bytes. A section without data says so. Nothing is
filled in, smoothed or carried over from another machine.
"""

from __future__ import annotations

import argparse
import http.server
import json
import statistics as st
import sys
from html import escape
from pathlib import Path

import campaign as engine
import ledger

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "twin"))
import cohort  # noqa: E402

CSS = """
:root{color-scheme:light;--bg:#fff;--ink:#191919;--dim:#666;--line:#e4e4e4;--s1:#257de0;--s2:#f47230;--wash:#f6f6f6}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#191919;--ink:#efefef;--dim:#9c9c9c;--line:#383838;--s1:#338ced;--s2:#e76624;--wash:#222}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:1080px;margin:0 auto;padding:32px 20px 64px}h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:44px 0 4px}
p{margin:4px 0 12px;max-width:76ch}.dim{color:var(--dim)}.box{background:var(--wash);padding:12px 16px;border-radius:6px;margin:12px 0}
.tiles{display:flex;flex-wrap:wrap;gap:12px 36px;margin:20px 0}.tiles b{display:block;font-size:24px;font-weight:600}.tiles span{color:var(--dim);font-size:13px}
.wide{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13.5px;margin:8px 0}
th,td{text-align:left;padding:6px 14px 6px 0;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--dim);font-weight:500}
.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}code{font-size:12.5px}svg{display:block;width:100%;min-width:760px;height:auto;margin:8px 0}
svg text{fill:var(--dim);font:12px system-ui,sans-serif}svg .name{fill:var(--ink)}.grid{stroke:var(--line)}
.ref{stroke:var(--dim);stroke-width:1.5;stroke-dasharray:6 4}.legend i{display:inline-block;width:10px;height:10px;border-radius:5px;margin:0 6px 0 14px}
summary{cursor:pointer;color:var(--dim)}
"""


def table(head: list[str], rows: list[list], numeric: set[int] = frozenset()) -> str:
    """Cells are escaped. A cell given as (html,) is trusted markup built here."""
    def cell(tag, i, x):
        return f"<{tag}{' class=n' if i in numeric else ''}>{x[0] if isinstance(x, tuple) else escape(str(x))}</{tag}>"

    body = "".join("<tr>" + "".join(cell("td", i, x) for i, x in enumerate(r)) + "</tr>" for r in rows)
    return "<div class=wide><table><tr>" + "".join(cell("th", i, x) for i, x in enumerate(head)) + f"</tr>{body}</table></div>"


def ticks(low: float, high: float, count: int = 5) -> list[float]:
    span = max(high - low, 1e-12)
    power = 10 ** len(str(int(span))) if span >= 1 else 1.0
    while span / power < count / 2:
        power /= 10
    step = next(power * m for m in (1, 2, 5, 10) if span / (power * m) <= count)
    first = -int(-low / step // 1) * step if low >= 0 else int(low / step) * step
    return [first + i * step for i in range(count + 2) if low <= first + i * step <= high + 1e-9]


def num(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 10 or v == int(v) else f"{v:g}"


def strips(rows: list[tuple[str, list[tuple[int, float]]]], low: float, high: float, ref: float | None, unit: str,
           marks: dict[str, float] | None = None) -> str:
    """One row per arm, one dot per run, a tick at the mean. `marks` adds an outside mean per arm."""
    left, right, step, top = 190, 90, 30, 26
    w, h = 1000, top + step * len(rows) + 34

    def x(v):
        return left + (min(max(v, low), high) - low) / (high - low) * (w - left - right)

    out = [f'<div class=wide><svg viewBox="0 0 {w} {h}" role="img" aria-label="{escape(unit)} of every run by arm">']
    for t in ticks(low, high):
        out.append(f'<line class=grid x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 6}" y2="{h - 30}"/>'
                   f'<text x="{x(t):.1f}" y="{h - 14}" text-anchor=middle>{num(t)}</text>')
    if ref is not None:
        out.append(f'<line class=ref x1="{x(ref):.1f}" x2="{x(ref):.1f}" y1="{top - 6}" y2="{h - 30}"/>'
                   f'<text x="{x(ref) - 6:.1f}" y="12" text-anchor=end>target {num(ref)}</text>')
    for i, (name, dots) in enumerate(rows):
        y = top + step * i + step / 2
        mean = st.fmean(v for _, v in dots)
        out.append(f'<text class=name x="{left - 14}" y="{y + 4:.1f}" text-anchor=end>{escape(name)}</text>')
        out += [f'<circle cx="{x(v):.1f}" cy="{y + ((s * 7) % 13 - 6):.1f}" r=4 fill="var(--s1)" fill-opacity=.45>'
                f'<title>{escape(name)}, seed {s}: {v:.1f}</title></circle>' for s, v in dots]
        if marks:
            m = x(marks[name])
            out.append(f'<path d="M{m:.1f} {y - 7:.1f}l7 7l-7 7l-7 -7z" fill="var(--s2)" stroke="var(--bg)" stroke-width=2>'
                       f'<title>{escape(name)}, M4 archive mean: {marks[name]:.1f}</title></path>')
        out.append(f'<line x1="{x(mean):.1f}" x2="{x(mean):.1f}" y1="{y - 11:.1f}" y2="{y + 11:.1f}" stroke="var(--ink)" stroke-width=2 />'
                   f'<text class=name x="{w - right + 14}" y="{y + 4:.1f}">{mean:,.1f}</text>')
    return "".join(out) + "</svg></div>"


def lines(series: list[tuple[str, str, list[tuple[float, float]]]], xlabel: str, ylabel: str, band=None) -> str:
    """Up to two named lines on one axis, optionally over a range band of the first."""
    left, right, top, w, h = 60, 150, 14, 1000, 300
    xs = [p[0] for _, _, pts in series for p in pts]
    ys = [p[1] for _, _, pts in series for p in pts] + [v for b in band or [] for v in b[1:]]
    x1, y1 = max(xs), max(ys) * 1.05 or 1.0

    def at(p):
        return f"{left + p[0] / x1 * (w - left - right):.1f},{h - 40 - p[1] / y1 * (h - 40 - top):.1f}"

    out = [f'<div class=wide><svg viewBox="0 0 {w} {h}" role="img" aria-label="{escape(ylabel)} against {escape(xlabel)}">']
    for t in ticks(0, y1):
        y = at((0, t)).split(",")[1]
        out.append(f'<line class=grid x1="{left}" x2="{w - right}" y1="{y}" y2="{y}"/>'
                   f'<text x="{left - 8}" y="{float(y) + 4:.1f}" text-anchor=end>{num(t)}</text>')
    for t in ticks(0, x1, 6):
        out.append(f'<text x="{at((t, 0)).split(",")[0]}" y="{h - 22}" text-anchor=middle>{num(t)}</text>')
    if band:
        edge = [at((x, hi)) for x, _, hi in band] + [at((x, lo)) for x, lo, _ in reversed(band)]
        out.append(f'<polygon points="{" ".join(edge)}" fill="var(--s1)" fill-opacity=.12 />')
    for name, color, pts in series:
        ex, ey = map(float, at(pts[-1]).split(","))
        out.append(f'<polyline points="{" ".join(map(at, pts))}" fill=none stroke="var({color})" stroke-width=2 stroke-linejoin=round />'
                   f'<circle cx="{ex}" cy="{ey}" r=4 fill="var({color})"/><text class=name x="{ex + 10}" y="{ey + 4}">{escape(name)}</text>')
    out.append(f'<text x="{(left + w - right) / 2}" y="{h - 4}" text-anchor=middle>{escape(xlabel)}</text>')
    return "".join(out) + f"</svg></div><p class=dim>Vertical axis: {escape(ylabel)}.</p>"


def curve(logs: list[list[dict]]) -> tuple[list, list]:
    """Median and full range of the training return over runs, at shared decision counts."""
    by: dict[int, list[float]] = {}
    for log in logs:
        for r in log:
            by.setdefault(r["steps"], []).append(r["ep_return"])
    keep = [(s / 1e6, v) for s, v in sorted(by.items()) if len(v) == len(logs)]
    return [(s, st.median(v)) for s, v in keep], [(s, min(v), max(v)) for s, v in keep]


NOT_MEASURED = "<p class=box><b>Not measured.</b> {}</p>"


class Page:
    def __init__(self, folder: Path | None):
        self.folder = folder
        self.log = engine.Log(folder / "events.jsonl") if folder else None
        self.plan = self.log.of("created")[0]["plan"] if folder else None
        self.items = ledger.ranked(ledger.load(ledger.MERGED))
        self.status = {h["slug"]: engine.verified_by(self.log, h["slug"]) if self.log and h["slug"] in self.plan["order"]
                       else ("ready to run" if h["runnable"] else "ruled out") for h in self.items}
        runnable = json.loads(engine.EXPERIMENTS.read_text())
        for h in self.items:
            if self.status[h["slug"]] == "ready to run" and h["slug"] not in runnable:
                self.status[h["slug"]] = "needs a patch"

    def rows(self, **match) -> list[dict]:
        return [e for e in self.log.of("launch", **match) if e["row"]["ok"]] if self.log else []

    def head(self) -> str:
        if not self.log:
            return ("<p class=box><b>No campaign has run on an M4 yet.</b> No time, throughput or utilization on this page comes from your "
                    "MacBook Air. What follows is the hypothesis ledger and the learning twin, which counts decisions on a CPU.</p>")
        h = self.plan["host"]
        where = f"{h.get('chip')}, {h.get('gpu_cores')} GPU cores, {h.get('model')}, macOS {h.get('macos')}"
        base = [e["row"]["total_s"] * 1000 for e in self.rows(slug="baseline", stage="aa")]
        hours = (self.log.events[-1]["t"] - self.log.events[0]["t"]) / 3600
        good = sum(s == "verified" for s in self.status.values())
        tiles = [(f"{st.median(base):.0f} ms" if base else "not measured", f"baseline, launch to verified score, median of {len(base)}"),
                 (good, "verified improvements"), (sum(s == "rejected" for s in self.status.values()), "rejected"),
                 (len(self.log.of("launch")), "launches"), (f"{hours:.1f} of {self.plan['hours']:g} h", "used")]
        stop = [f" Last stop: {escape(e['reason'])}." for e in self.log.of("stopped")][-1:]
        fake = ("" if str(h.get("chip")).startswith("Apple M") else
                "<p class=box><b>Simulated campaign.</b> These numbers come from a test program, not from a Mac.</p>")
        return (fake + f"<p class=dim>{escape(where)}. Commit <code>{self.plan['commit'][:10]}</code>.{''.join(stop)}</p><div class=tiles>"
                + "".join(f"<div><b>{escape(str(v))}</b><span>{escape(k)}</span></div>" for v, k in tiles) + "</div>")

    def verified(self) -> str:
        out = "<h2>Verified improvements</h2>"
        rows = []
        for h in self.items:
            if self.status[h["slug"]] == "verified":
                d = self.log.of("verdict", slug=h["slug"], stage="confirm")[0]["numbers"]
                scale, unit = (1000, "ms") if d["metric"] == "total_s" else (1e-6, "M/s")
                g = d["gain"]
                rows.append([(f"<code>{h['slug']}</code>",), f"{g['median'] * scale:.1f} {unit}", f"{g['low'] * scale:.1f} to {g['high'] * scale:.1f}",
                             f"{d['score_diff']['mean']:+.1f}", " / ".join(map(str, d["misses"]["700"])), d["pairs"]])
        if rows:
            return out + table(["Hypothesis", "Median gain", "Interval", "Score change", "Below 700, control / candidate", "Pairs"], rows, {1, 2, 3, 4, 5})
        return out + NOT_MEASURED.format("An improvement appears here after it passes a screen, a confirmation on fresh seeds, cold launches and "
                                         "an audit by the original evaluator, on Apple hardware.")

    def curves(self) -> str:
        out = "<h2>Learning curves</h2>"
        paths = [self.folder / e["path"] / "train.jsonl" for e in self.rows(slug="baseline", stage="aa", arm="control")]
        logs = [[json.loads(x) for x in p.read_text().splitlines()] for p in paths if p.is_file()]
        if logs:
            mid, band = curve(logs)
            out += f"<p>Training return of {len(logs)} baseline launches of this campaign. The line is the median, the band is the full range.</p>"
            out += lines([("baseline", "--s1", mid)], "million decisions", "training return over recent games", band)
        else:
            out += NOT_MEASURED.format("Learning curves from the Mac appear after the first baseline launches.")
        path = HERE / "twin/results/curves.jsonl"
        if path.exists():
            runs = [json.loads(x) for x in path.read_text().splitlines()]
            mid, band = curve([r["log"] for r in runs])
            out += (f"<p>The learning twin, {len(runs)} seeds of the unchanged recipe. The median rises, but the range stays wide: training "
                    "return is averaged over few finished games and does not predict the final score.</p>")
            out += lines([("twin", "--s1", mid)], "million decisions", "training return over recent games", band)
        return out

    def hardware(self) -> str:
        out, found = "<h2>Hardware utilization</h2>", False
        for e in self.log.of("sustained") if self.log else []:
            d = json.loads((self.folder / e["path"] / "sustained.json").read_text())
            if len(d["windows"]) < 2:
                continue
            found = True
            out += f"<p><b>{escape(e['slug'])}</b>, {d['windows'][-1]['t_s']:.0f} s of uninterrupted training.</p>"
            out += lines([("decisions/s", "--s1", [(r["t_s"], r["sps"] / 1e6) for r in d["windows"]])], "seconds", "million decisions per second")
            busy = [(r["t_s"], r["gpu_busy"]) for r in d["samples"] if r["gpu_busy"] is not None]
            hot = [r["thermal"] for r in d["samples"] if r["thermal"] is not None]
            if len(busy) > 1:
                out += lines([("GPU busy", "--s2", busy)], "seconds", "GPU busy, percent, sampled from IORegistry")
            out += f"<p class=dim>Highest thermal pressure level: {num(max(hot)) if hot else 'not readable'}.</p>"
        rows = self.rows(slug="baseline", stage="aa")
        if rows:
            found = True
            med = {k: st.median(e["row"]["phase_ms"][k] for e in rows) for k in rows[0]["row"]["phase_ms"]}
            out += table(["Phase of one rollout, baseline", "Median ms"], [[k.removesuffix("_ms"), f"{v:.3f}"] for k, v in med.items()], {1})
        return out if found else out + NOT_MEASURED.format("Sustained throughput, GPU busy time and thermal pressure come from the baseline's ten-minute run.")

    def twin(self) -> str:
        out = ("<h2>Learning twin</h2><p>A CPU copy of the trainer's math that plays the same games and is scored by the same rules. It can say how "
               "many decisions an arm needs. It cannot say how long they take on an M4, and an arm that looks good here is still unverified.</p>")
        for path in sorted((HERE / "twin/specs").glob("*.json"), key=lambda p: json.loads(p.read_text())["seeds"][0]):
            spec = json.loads(path.read_text())
            runs = cohort.load(spec["name"])
            if not runs:
                continue
            label = spec.get("labels", {})
            archive = {label.get(a, a): v[0] for a, v in spec.get("archive", {}).get("arms", {}).items()}
            dots = [(label.get(a, a), [(r["seed"], r["score"] or 0.0) for r in runs if r["arm"] == a]) for a in spec["arms"]]
            dots = [d for d in dots if d[1]]
            low = min(v for _, d in dots for _, v in d)
            seeds = len({r["seed"] for r in runs})
            out += (f"<h3>{escape(spec['name'])}</h3><p>{escape(spec['question'])} <span class=dim>{seeds} seeds per arm, one dot per run, a bar at the "
                    "mean, which is printed on the right.</span></p>" + ("<p class=legend><i style='background:var(--s1)'></i>twin run"
                    "<i style='background:var(--s2)'></i>mean of 24 archived runs on an M4 Mac mini</p>" if archive else "")
                    + strips(dots, low // 100 * 100, 864, 700.0, "final score", archive))
            body = [[label.get(r["arm"], r["arm"]), r["n"], f"{r['decisions']:,}", f"{r['mean']:.1f}", f"{r['low']:.1f}", r["n"] - r["hits"],
                     sum(1 for x in runs if x["arm"] == r["arm"] and (x["score"] or 0) < 800),
                     f"{r['diff']:+.1f} [{r['diff_ci'][0]:+.1f}, {r['diff_ci'][1]:+.1f}]"] for r in cohort.summarize(runs, spec["arms"])]
            out += ("<details><summary>Table and rule</summary><p>" + escape(spec["rule"]) + "</p>" + table(
                ["Arm", "Runs", "Decisions", "Mean", "Lowest", "Below 700", "Below 800", "Mean minus first arm, 95% interval"], body, set(range(1, 8))) + "</details>")
        return out

    def failures(self) -> str:
        out = "<h2>Failures and rejections</h2>"
        rows = []
        if self.log:
            rows = [[(f"<code>{escape(e['slug'])}</code>",), e["stage"], e["verdict"], e["reason"]] for e in self.log.of("verdict")
                    if e["verdict"] in ("rejected", "inconclusive", "failed")]
            rows += [[(f"<code>{escape(e['slug'])}</code>",), e["stage"], "launch failed", f"{e['arm']}, seed {e['seed']}: {e['row'].get('error', '')}"]
                     for e in self.log.of("launch") if not e["row"]["ok"]]
            rows += [[(f"<code>{escape(e['slug'])}</code>",), "sustained", "ended early", f"exit code {e['ended_early']}"]
                     for e in self.log.of("sustained") if e["ended_early"] is not None]
        rows += [[(f"<code>{h['slug']}</code>",), "ledger", "ruled out", h["note"]] for h in self.items if not h["runnable"]]
        return out + table(["Hypothesis", "Stage", "Outcome", "Reason"], rows)

    def hypotheses(self) -> str:
        rows = []
        for i, h in enumerate(self.items, 1):
            more = (f"<details><summary>{escape(h['title'])}</summary><p>{escape(h['mechanism'])}</p><p><b>Falsified if</b> "
                    f"{escape(h['experiment']['falsified_if'])}</p><p><b>Could regress</b> {escape('; '.join(map(str, h['regressions'])))}</p></details>")
            note = f"<p class=dim>{escape(h['note'])}</p>" if h["note"] and h["runnable"] else ""
            rows.append([i, (f"<code>{h['slug']}</code>{more}{note}",), h["agent"], "{:g}, {:g}, {:g}".format(*h["saving_ms"]), f"{h['confidence']:.2f}",
                         f"{h['expected_ms']:.1f}", f"{h['compute_minutes']:g}", h["complexity"], self.status[h["slug"]]])
        return ("<h2>Hypothesis ledger</h2><p>Ranked by expected saving per minute of M4 time. Savings are the agents' estimates against published Mac mini "
                "medians. They are not measurements, and overlapping ones do not add up.</p>" + table(
                    ["#", "Hypothesis", "Agent", "Estimated saving ms: low, mid, high", "Confidence", "Expected ms", "Minutes", "Complexity", "Status"],
                    rows, {0, 3, 4, 5, 6, 7}))

    def html(self, refresh: int = 0) -> str:
        meta = f'<meta http-equiv=refresh content={refresh}>' if refresh else ""
        return (f'<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width">{meta}'
                f"<title>MetalSwarm</title><style>{CSS}</style></head><body><main><h1>MetalSwarm</h1>" + self.head() + self.verified()
                + self.curves() + self.hardware() + self.twin() + self.failures() + self.hypotheses() + "</main></body></html>\n")


def serve(folder: Path | None, port: int) -> None:
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/":
                self.send_error(404)
                return
            body = Page(folder).html(refresh=15).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    print(f"http://127.0.0.1:{port}/", flush=True)
    http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("build", "serve"))
    p.add_argument("--campaign", type=Path)
    p.add_argument("--out", type=Path, default=HERE / "dashboard.html")
    p.add_argument("--port", type=int, default=8700)
    a = p.parse_args()
    if a.cmd == "serve":
        serve(a.campaign, a.port)
    else:
        a.out.write_text(Page(a.campaign).html())
        print(a.out)
