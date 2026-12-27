"""Documents, dashboard and bundles, all drawn from the journal. The same record gives the same bytes."""

from __future__ import annotations

import gzip
import io
import json
import math
import sys
import tarfile

import time
from html import escape
from pathlib import Path

import evaluator as ev
import hypothesis as hy
from record import HERE, SWARM, Lab, campaign, digest

import dashboard as page  # MetalSwarm's table and style

OUT = HERE  # where the generated files go

DECIDED = ("supported", "refuted", "inconclusive")
STATUS_MARK = {"verified": "●", "supported": "◐", "refuted": "✕", "inconclusive": "?", "disputed": "!", "invalid": "⊘", "observed": "○", "blocked": "–", "registered": "·", "running": "…", "withdrawn": "⊖"}

def day(t: float) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(t))

def machine(facts: dict) -> str:
    return f"{facts['chip']}, {facts['model'] or facts['platform']}"

def waiting(lab: Lab, hid: str) -> list[str]:
    """Names of the target Macs on which a hypothesis is still undecided."""
    return [t["name"] for site, t in ev.TARGETS.items() if lab.standing(hid, site) in ("registered", "blocked", "running")]

def record(lab: Lab) -> list[dict]:
    """Every experiment with its registration, verdict and verification."""
    names = {e["version"]: e for e in lab.journal.of("registered")}
    out = []
    for f in lab.journal.of("frozen"):
        p = f["plan"]
        verdict = lab.journal.of("verdict", experiment=p["id"])
        checks = lab.journal.of("verification", experiment=p["id"])
        later = any(q["plan"]["hypothesis"] == p["hypothesis"] and q["plan"]["site"] == p["site"] and q["n"] > f["n"] for q in lab.journal.of("frozen"))
        out.append({"plan": p, "frozen": f, "latest": not later, "spec": names[p["version"]]["spec"], "verdict": verdict[0] if verdict else None, "check": checks[-1] if checks else None,
                    "status": lab.standing(p["hypothesis"], p["site"])})
    return out

def ratio(n: dict | None) -> str:
    s = (n or {}).get("speedup")
    return f"{s['estimate']:.3f} [{s['low']:.3f}, {s['high']:.3f}]" if isinstance(s, dict) else f"{s:.3f} [{n['low']:.3f}, {n['high']:.3f}]" if s else "–"

def again(plan: dict) -> str:
    """How to measure an experiment again. A repeat needs the evaluator that made the claim."""
    command = f"`python3 bench/metalswarm/lab/lab.py verify {plan['id']}`"
    if plan["evaluator"] == json.loads(ev.LOCK.read_text())["hash"]:
        return command
    return f"the evaluator has changed since. `bundles/{plan['id']}.tar.gz` holds the old one and says how to run it"


SHARED_COST = ("Each batch also pays for waking the benchmark process. The evaluator measures that with empty requests and takes the least of them out of both arms. "
               "Experiments whose plan names an older evaluator did not do this, and their speedups are understated by a few percent.")

HEADER = "<!-- Written by `lab.py report` from the journal. Edit the journal's inputs, not this file. -->\n\n"

def discoveries(lab: Lab, rows: list[dict]) -> str:
    good = [r for r in rows if r["status"] == "verified" and r["verdict"] and r["latest"]]
    lines = ["# Verified discoveries", "", HEADER.strip(), "", "A result is listed here only after a frozen plan, a passed test at its own level, and a separate confirmation on new seeds. "
             "Each one holds for the machine it names and for nothing else.", "", SHARED_COST, ""]
    # By site, not by the plan's `target`: an old plan keeps the flag it was frozen with.
    ran, mac = {r["plan"]["site"] for r in rows}, lambda r: r["plan"]["host"]["platform"] == "macos-arm64"
    rest = [r for r in good if r["plan"]["site"] not in ev.TARGETS]
    groups = [(f"On a {t['name']}", [r for r in good if r["plan"]["site"] == site], "None yet." if site in ran else "None. No experiment has run on it yet.") for site, t in ev.TARGETS.items()]
    groups += [("On other Macs", macs, "")] if (macs := [r for r in rest if mac(r)]) else []
    groups += [("On other machines", [r for r in rest if not mac(r)], "None.")]
    for title, some, empty in groups:
        lines += [f"## {title}", ""]
        if not some:
            lines += [empty, ""]
        elif title == "On other machines":
            lines += ["These prove that the laboratory works. **They are not evidence about Apple silicon.**", ""]
        for r in some:
            p, n, c = r["plan"], r["verdict"]["numbers"], r["check"]
            lines += [f"### {r['spec']['title']}", "", f"`{p['id']}`, {day(r['verdict']['t'])}, {machine(p['host'])}, owner {p['agent']}", "",
                      "| | Speedup, 95% one-sided bounds | Launches |", "|---|---|---:|",
                      f"| Confirmatory test | {ratio(n)} | {n.get('clean', '–')} of {n.get('launches', '–')} |", f"| Independent repeat by {c['agent']} | {ratio(c['numbers'])} | {c['numbers'].get('clean', '–')} |", "",
                      f"- **Predicted:** {r['spec']['prediction']}", f"- **Mechanism proposed:** {r['spec']['mechanism']}", f"- **Test level:** {p['alpha']:.2g} for test {p.get('test_index', '–')} on this kind of machine, p = {n['speedup']['p']:.2g}" if "speedup" in n else "- **Test level:** see the campaign",
                      *([f"- **First call:** {n['cold_speedup']['estimate']:.2f} times the baseline's speed [{n['cold_speedup']['low']:.2f}, {n['cold_speedup']['high']:.2f}]"] if "cold_speedup" in n else []),
                      *([f"- **Sustained:** {n['sustained_speedup']:.2f} times as fast in the last third of sustained runs"] if "sustained_speedup" in n else []),
                      *([f"- **Accuracy:** worst error {n['worst_error']['candidate']:.2g} rounding units against {n['worst_error']['baseline']:.2g} for the baseline"] if n.get("worst_error") else []),
                      f"- **Limits:** {r['spec']['scope']['limits']}", f"- **Reproduce:** {again(p)}", ""]
    return "\n".join(lines)

def negatives(lab: Lab, rows: list[dict]) -> str:
    lines = ["# Negative results", "", HEADER.strip(), "", "Refuted, inconclusive, invalid and exploratory results, kept so that nobody pays for them twice. "
             "Refuted means the data exclude the predicted effect. Inconclusive means they do not settle it, which is not evidence of no effect.", ""]
    for status, title in (("refuted", "Refuted"), ("inconclusive", "Inconclusive"), ("supported", "Supported once, not confirmed"), ("disputed", "Disputed by the verifier"), ("invalid", "Invalid candidates"), ("withdrawn", "Withdrawn before testing"), ("observed", "Exploratory observations")):
        some = [r for r in rows if r["status"] == status and r["verdict"] and r["latest"]]
        lines += [f"## {title}", ""]
        if status in ("invalid", "withdrawn"):
            bad = lab.rows("select * from standing where status=? order by n", status)
            lines += [f"- `{b['hypothesis']}`{'' if status == 'withdrawn' else ' on ' + b['site']}: {b['why']}" for b in bad] or ["None."]
        else:
            for r in some:
                n = r["verdict"]["numbers"]
                error = f", error {n['error_ratio']['estimate']:.2g} times the baseline's" if "error_ratio" in n else ""
                lines += [f"- **{r['spec']['title']}.** {r['verdict']['reason'][0].upper() + r['verdict']['reason'][1:]}. Speedup {ratio(n)}{error}. "
                          f"`{r['plan']['id']}`, {machine(r['plan']['host'])}, stated confidence {r['spec']['confidence']:g}."]
            lines += [] if some else ["None."]
        lines.append("")
    rulings = json.loads((SWARM / "ledger/rulings.json").read_text())
    lines += ["## Inherited from MetalSwarm", "", "Ideas that MetalSwarm's ledger ruled out or marked down before this laboratory existed. The learning twin counts decisions and measures no time.", ""]
    lines += [f"- `{k}`: {v['note']}" for k, v in sorted(rulings.items())]
    todo = [(h, waiting(lab, h["id"])) for h in lab.rows("select id, title from hypotheses order by id")]
    lines += ["", "## Not yet tested on every target Mac", ""] + ([f"- `{h['id']}`: {h['title'].rstrip('.')}. Undecided on: {', '.join(on)}." for h, on in todo if on] or ["None."])
    return "\n".join(lines) + "\n"

def reproducibility(lab: Lab, rows: list[dict]) -> str:
    decided = [r for r in rows if r["verdict"] and r["verdict"]["verdict"] in DECIDED]
    repeats = [r for r in decided if r["check"] and r["check"]["numbers"]]
    controls, runs = lab.journal.of("control"), lab.rows("select contaminated, ok from runs")
    hosts = {json.dumps(e["host"], sort_keys=True): e["host"] for e in lab.journal.of("session") + controls + [r["plan"] for r in rows]}
    lines = ["# Reproducibility report", "", HEADER.strip(), "", "## What was measured, and where", ""]
    lines += [f"- {machine(h)}, {h['cpus']} CPUs, {h['memory_gb']} GB, {(h['compiler'] or ['unknown compiler'])[0]}. {f'**Target, `{ev.site(h)}`.**' if ev.is_target(h) else 'Not a target.'}" for h in hosts.values()] or ["- Nothing yet."]
    if unseen := [t["name"] for site, t in ev.TARGETS.items() if site not in {ev.site(h) for h in hosts.values()}]:
        lines += ["", f"**Not run yet on:** {', '.join(unseen)}. Every number below describes the machines above and no other."]
    if not any(h["platform"] == "macos-arm64" for h in hosts.values()):
        lines += ["", "The Metal, Neural Engine and SME programs have never executed."]
    lines += ["", "## The instrument", "", f"- Evaluator `{json.loads(ev.LOCK.read_text())['hash'][:16]}`, {len(ev.protected())} locked files.",
              f"- {len(runs)} launches, {sum(r['contaminated'] for r in runs)} disturbed by other programs and left out of the timing, {sum(not r['ok'] for r in runs)} failed."]
    lines += [f"- {sum(r['plan']['evaluator'] == h for r in rows)} experiments ran under the earlier evaluator `{h[:16]}`, at commit `{next(r['plan']['commit'] for r in rows if r['plan']['evaluator'] == h)[:8]}`."
              for h in dict.fromkeys(r["plan"]["evaluator"] for r in rows) if h != json.loads(ev.LOCK.read_text())["hash"]]
    lines += [f"- {SHARED_COST}"]
    lines += [f"- A/A control on {machine(c['host'])}, {day(c['t'])}: {'passed' if c['passed'] else '**failed**'}. Two copies of one kernel differ by a factor between {c['numbers'].get('low', math.nan):.4f} and {c['numbers'].get('high', math.nan):.4f}, limit {c['margin']:.0%}." for c in controls]
    lines += ["", "## Repeats", "", "The repeat uses separate driver, statistics and reference code, and new seeds. It shares the compiler call, the sandbox and the C host program.", ""]
    if repeats:
        lines += ["| Experiment | First | Repeat | Outcome |", "|---|---|---|---|"] + [f"| `{r['plan']['id']}` | {ratio(r['verdict']['numbers'])} | {ratio(r['check']['numbers'])} | {r['check']['verdict']} |" for r in repeats]
    else:
        lines += ["None yet."]
    audited = [r for r in decided if r["check"] and r["check"]["verdict"] == "audited"]
    lines += ["", f"{len(audited)} refuted or inconclusive verdicts were recomputed from their raw launches with different statistics, and agreed. They were not measured again.", "", "## Every experiment", "",
              "| Experiment | Stage | Verdict | Level | Seed commitment | Raw record |", "|---|---|---|---:|---|---|"]
    lines += [f"| `{r['plan']['id']}` | {r['plan']['stage']} | {r['verdict']['verdict'] if r['verdict'] else 'open'} | {'–' if r['plan']['alpha'] is None else format(r['plan']['alpha'], '.2g')} | `{r['plan']['commitment'][:12]}` | {len(lab.journal.of('run', experiment=r['plan']['id']))} files |" for r in rows]
    lines += ["", "## Benchmark suites", ""]
    for e in latest_suites(lab):
        lines += [f"### {suite_title(e)}", ""]
        if e["skipped"]:
            lines += [f"Not measured: {e['skipped']}.", ""]
            continue
        lines += [f"{e['unit'][0].upper() + e['unit'][1:]}, {machine(e['host'])}, {day(e['t'])}.", "", "| Point | Median | Range |", "|---|---:|---|"]
        lines += [f"| {p['label']} | {p['skipped']} | |" if "skipped" in p else f"| {p['label']} | {p['value']:.4g} | {p['low']:.4g} to {p['high']:.4g}{', disturbed' if p['contaminated'] else ''} |" for p in e["points"]] + [""]
    lines += ["## Check it yourself", "", "```bash", "python3 bench/metalswarm/lab/lab.py verify", "```", "", "This rehashes every artifact, checks the journal's chain and that it extends the committed one, and recomputes every verdict from raw launches. Add an experiment's name to measure it again.", ""]
    return "\n".join(lines)

def latest_suites(lab: Lab) -> list[dict]:
    """The newest run of each suite on every target Mac, or the newest anywhere if no target has run it."""
    out: dict[str, dict[str, dict]] = {}
    for e in lab.journal.of("suite"):
        out.setdefault(e["name"], {})[ev.target(e["host"]) or ""] = e
    return [runs[site] for runs in out.values() for site in ([s for s in ev.TARGETS if s in runs] or [""])]

def suite_title(e: dict) -> str:
    return e["title"] + (f", {ev.TARGETS[site]['name']}" if (site := ev.target(e["host"])) else "")

# Dashboard

def intervals(rows: list[tuple[str, float, float, float, float | None, str]], unit: str, log: bool = False) -> str:
    """Dots with their range, one row each. An optional hollow tick marks the value that was predicted."""
    w, left, right, step = 1040, 300, 130, 30
    values = [v for r in rows for v in (r[1], r[2], r[3], r[4]) if v is not None]
    f = math.log if log else float
    low, high = min(values) * (0.97 if log else 0), max(values) * 1.03
    x = lambda v: left + (f(v) - f(low)) / (f(high) - f(low) or 1) * (w - left - right)  # noqa: E731
    marks = [t for t in ((0.5, 0.75, 1, 1.25, 1.5, 2, 3, 5, 7.5, 10) if log else page.ticks(low, high)) if low <= t <= high]
    height = step * len(rows) + 34
    out = [f"<svg viewBox='0 0 {w} {height}' role=img aria-label='{escape(unit)}'>"]
    out += [f"<line class={'ref' if log and t == 1 else 'grid'} x1={x(t):.1f} x2={x(t):.1f} y1=6 y2={height - 26} /><text x={x(t):.1f} y={height - 8} text-anchor=middle>{t:g}</text>" for t in marks]
    for i, (name, value, a, b, wanted, note) in enumerate(rows):
        y = 20 + i * step
        out.append(f"<g><title>{escape(name)}: {value:.4g} {escape(unit)}, {a:.4g} to {b:.4g}. {escape(note)}</title><rect x=0 y={y - step / 2:.1f} width={w} height={step} fill=transparent />"
                   f"<text class=name x={left - 14} y={y + 4} text-anchor=end>{escape(name)}</text><line x1={x(a):.1f} x2={x(b):.1f} y1={y} y2={y} stroke='var(--s1)' stroke-width=2 />"
                   f"<circle cx={x(value):.1f} cy={y} r=5 fill='var(--s1)' stroke='var(--bg)' stroke-width=2 />"
                   + (f"<line x1={x(wanted):.1f} x2={x(wanted):.1f} y1={y - 9} y2={y + 9} stroke='var(--ink)' stroke-width=2 />" if wanted else "")
                   + f"<text x={w - right + 14} y={y + 4}>{value:.4g}</text></g>")
    return "<div class=wide>" + "".join(out) + "</svg></div>"

def dashboard(lab: Lab, rows: list[dict]) -> str:
    h = lab.rows("select * from hypotheses order by registered")
    order = list(ev.TARGETS)
    stand = sorted(lab.rows("select * from standing order by n"), key=lambda z: order.index(z["site"]) if z["site"] in order else len(order))
    count = lambda *s: sum(x["status"] in s for x in stand)  # noqa: E731
    open_on = {x["id"]: on for x in h if (on := waiting(lab, x["id"]))}
    events = lab.journal.events
    on_target = any(ev.is_target(e["host"]) for e in lab.journal.of("session") + [r["plan"] for r in rows])
    here = {site: sum(z["status"] == "verified" and z["site"] == site for z in stand) for site in order}
    tiles = [*((n, f"verified, {ev.TARGETS[site]['name']}") for site, n in here.items()), (count("verified") - sum(here.values()), "verified, other machines"),
             (count("refuted"), "refuted"), (count("inconclusive", "supported", "disputed"), "unsettled"), (len(open_on), f"of {len(h)} undecided on a target Mac")]
    body = ["<h1>MetalSwarm laboratory</h1>", f"<p class=dim>{len(events)} journal events, last {day(events[-1]['t'])}. Evaluator {json.loads(ev.LOCK.read_text())['hash'][:12]}.</p>" if events else ""]
    if not on_target:
        body.append("<div class=box><b>No experiment has run on a target Mac.</b> Everything measured below comes from the machine it names. It shows that the laboratory works and says nothing about Apple silicon.</div>")
    body.append("<div class=tiles>" + "".join(f"<div><b>{n}</b><span>{t}</span></div>" for n, t in tiles) + "</div>")
    timed: dict[str, list] = {}  # one chart per kind of machine, because their numbers do not compare
    for r in sorted(rows, key=lambda r: order.index(r["plan"]["site"]) if r["plan"]["site"] in order else len(order)):
        if r["verdict"] and r["latest"] and (s := r["verdict"]["numbers"].get("speedup")):
            where = ev.TARGETS[r["plan"]["site"]]["name"] if r["plan"]["site"] in order else machine(r["plan"]["host"])
            timed.setdefault(where, []).append((r["plan"]["hypothesis"], s["estimate"], s["low"], s["high"], r["plan"]["accept"]["min_speedup"], f"{r['status']}: {r['verdict']['reason']}"))
    body += ["<h2>Speed against each baseline</h2>", "<p class=dim>Baseline time over candidate time, with 95% one-sided bounds. The dashed line is no change. A solid tick is the least that was predicted. A fast candidate can still be refuted for its accuracy.</p>",
             *(f"<p><b>{escape(where)}</b></p>" + intervals(sorted(some, key=lambda t: -t[1]), "times as fast", log=True) for where, some in timed.items())]
    body += [] if timed else ["<p>No experiment has been timed yet.</p>"]
    table = []
    for z in stand:
        x = next(x for x in h if x["id"] == z["hypothesis"])
        r = next((r for r in reversed(rows) if r["plan"]["hypothesis"] == x["id"] and r["plan"]["site"] == z["site"] and r["verdict"]), None)
        if z["status"] not in ("blocked", "registered"):
            table.append([(f"<span style='white-space:nowrap'>{STATUS_MARK.get(z['status'], '')} {z['status']}</span>",), (f"<b>{escape(x['title'])}</b><br><span class=dim>{escape(x['id'])}, {escape(x['agent'])}</span>",),
                          f"{x['confidence']:.2f}", r["verdict"]["reason"] if r else z["why"], r["check"]["verdict"] if r and r["check"] else "–", machine(r["plan"]["host"]) if r else "every target" if z["status"] == "withdrawn" else z["site"]])
    body += ["<h2>Results</h2>", page.table(["Status", "Claim and owner", "Stated confidence", "Outcome", "Second opinion", "Machine"], table, {2}) if table else "<p>None yet.</p>"]
    todo = [[x["title"], x["agent"], f"{x['confidence']:.2f}", f"{json.loads(x['spec'])['budget']['minutes']:g}", ", ".join(open_on[x["id"]])] for x in h if x["id"] in open_on]
    body += ["<h2>Undecided on a target Mac</h2>", page.table(["Claim", "Owner", "Stated confidence", "Minutes budgeted", "Undecided on"], todo, {2, 3}) if todo else "<p>Nothing.</p>"]
    for e in latest_suites(lab):
        body += [f"<h2>{escape(suite_title(e))}</h2>"]
        points = [p for p in e["points"] if "skipped" not in p]
        if not points:
            body.append(f"<p class=dim>Not measured. {escape(str(e['skipped']))}.</p>")
            continue
        missing = [p for p in e["points"] if "skipped" in p]
        body += [f"<p class=dim>{escape(e['unit'][0].upper() + e['unit'][1:])}, {escape(machine(e['host']))}. The line spans the {'95% bounds' if e['name'] == 'matmul' else 'range of nine calls'}."
                 + "".join(f" {escape(p['label'])}: {escape(p['skipped'])}." for p in missing) + "</p>",
                 intervals([(p["label"], p["value"], p["low"], p["high"], None, "disturbed by another program" if p["contaminated"] else "") for p in points], e["unit"])]
    people = []
    for agent, a in hy.agents().items():
        import director

        c = director.calibration(lab, agent)
        q = lab.one("select sum(kind='question' and closed=0) as q, sum(kind='idea') as i, sum(kind not in ('question','idea')) as f from notes where agent=?", agent)
        used = lab.one("select coalesce(sum(amount),0) as m from spend where agent=? and resource='machine_minutes'", agent)["m"]
        people.append([a["division"], a["name"], q["q"] or 0, q["i"] or 0, q["f"] or 0, f"{c['supported']} of {c['decided']}" if c["decided"] else "–", f"{c['brier']:.2f}" if c["brier"] is not None else "–", f"{used:.1f}"])
    body += ["<h2>Agents</h2>", "<p class=dim>Brier score compares stated confidence with verdicts. Zero is perfect, 0.25 is a coin toss.</p>",
             page.table(["Division", "Agent", "Open questions", "Ideas held", "Findings", "Supported", "Brier", "Machine minutes"], people, {2, 3, 4, 5, 6, 7})]
    sessions = [[day(e["t"]), "; ".join(f"{d['id']}: {d['status']}" for d in e["done"]) or "nothing", e["reason"], f"{e['hours'] * 60:.1f}"] for e in lab.journal.of("session_end")]
    body += ["<h2>Campaigns</h2>", page.table(["Date", "Work", "Ended because", "Minutes"], sessions, {3}) if sessions else "<p>None yet.</p>"]
    return f"<!DOCTYPE html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>MetalSwarm laboratory</title><style>{page.CSS}</style><main>{''.join(body)}</main></html>\n"

def build(lab: Lab) -> int:
    rows = record(lab)
    for name, text in (("VERIFIED_DISCOVERIES.md", discoveries(lab, rows)), ("NEGATIVE_RESULTS.md", negatives(lab, rows)), ("REPRODUCIBILITY_REPORT.md", reproducibility(lab, rows)), ("dashboard.html", dashboard(lab, rows))):
        (OUT / name).write_text(text)
        print(f"wrote {name}")
    path = OUT / "HARDWARE_CAPABILITIES.json"
    data = json.loads(path.read_text())
    data["measured_on_targets"] = {site: {e["name"]: {"date": day(e["t"]), "unit": e["unit"], "points": {p["label"]: p["value"] for p in e["points"] if "value" in p}}
                                          for e in latest_suites(lab) if ev.target(e["host"]) == site and not e["skipped"]} for site in ev.TARGETS}
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    return 0

# Bundles

def bundle(lab: Lab, experiment: str, out: Path | None) -> int:
    """One result with everything needed to check it and to measure it again elsewhere."""
    r = next((r for r in record(lab) if r["plan"]["id"] == experiment), None)
    if not r or not r["verdict"]:
        raise ev.Refuse(f"no decided experiment {experiment}")
    import director

    files = {"hypothesis.json": r["spec"], "plan.json": r["plan"], "verdict.json": {k: r["verdict"][k] for k in ("verdict", "reason", "numbers", "secret")}, "rows.json": director.rows_of(lab, experiment),
             "verification.json": {k: v for k, v in (r["check"] or {}).items() if k not in ("prev",)}}
    data = {k: (json.dumps(v, indent=1, sort_keys=True) + "\n").encode() for k, v in files.items()}
    data |= {f"sources/{arm}": lab.store.get(key) for arm, key in r["plan"]["sources"].items()}
    code = [*ev.protected(), ev.LOCK, SWARM / "ledger.py", HERE / "AGENT_REGISTRY.json"]
    data |= {f"metalswarm/{p.relative_to(SWARM)}": p.read_bytes() for p in code}
    if ev.require_lock() != r["plan"]["evaluator"]:
        raise ev.Refuse("the evaluator has changed since this experiment, so a bundle would hold the wrong one. Check out the commit in its plan")
    data["README.txt"] = f"""{r['spec']['title']}
{r['verdict']['verdict']}: {r['verdict']['reason']}
Measured on {machine(r['plan']['host'])}. It holds for that machine and no other.

Check the record, from a clone of the repository:
  python3 bench/metalswarm/lab/lab.py check-bundle THIS_FILE.tar.gz

Audit it, and measure it again on your machine if it was supported:
  mkdir -p empty && python3 metalswarm/lab/verifier.py plan.json verdict.json rows.json sources "$PWD/empty"
""".encode()
    data["MANIFEST.sha256"] = "".join(f"{digest(v)}  {k}\n" for k, v in sorted(data.items())).encode()
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, content in sorted(data.items()):
            info = tarfile.TarInfo(f"{experiment}/{name}")
            info.size, info.mode = len(content), 0o644
            tar.addfile(info, io.BytesIO(content))
    path = out or OUT / "bundles" / f"{experiment}.tar.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(raw.getvalue(), mtime=0))
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB, sha256 {campaign.sha(path)[:16]})")
    return 0

def check_bundle(path: Path) -> int:
    """Hashes, then the same audit the verifier runs. Reads the bundle as data and executes nothing from it."""
    import verifier

    with tarfile.open(path) as tar:
        data = {m.name.split("/", 1)[1]: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}
    want = dict(reversed(line.split("  ", 1)) for line in data.pop("MANIFEST.sha256").decode().splitlines())
    bad = [f"{k}: hash differs" for k in want.keys() | data.keys() if k not in data or want.get(k) != digest(data[k])]
    plan, verdict, rows = (json.loads(data[f"{n}.json"]) for n in ("plan", "verdict", "rows"))
    for arm, key in plan["sources"].items():
        if digest(data[f"sources/{arm}"]) != key:
            bad.append(f"the {arm} source is not the one in the plan")
    if plan["stage"] == "confirm" and not bad:
        bad += verifier.audit(plan, rows, verdict)
    print("\n".join(bad) or f"OK {plan['id']}: {verdict['verdict']}, {len(rows)} launches, {len(want)} files", file=sys.stderr if bad else sys.stdout)
    return bool(bad)
