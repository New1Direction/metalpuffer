#!/usr/bin/env python3
"""The central hypothesis ledger: validate, merge and rank.

  ledger.py check FILE...    validate agent output, including that every quote exists
  ledger.py merge            check ledger/inbox/*.json and write ledger/hypotheses.json
  ledger.py rank [--md]      print hypotheses by expected saving per compute minute

Status is never stored here. It is derived from a campaign's event log, so a
hypothesis cannot be marked verified by editing this file.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INBOX = HERE / "ledger/inbox"
MERGED = HERE / "ledger/hypotheses.json"
# What was learned after an agent wrote a hypothesis: {slug: {"runnable", "confidence", "note"}}.
# The agent's own numbers stay as submitted.
RULINGS = HERE / "ledger/rulings.json"

AGENTS = ("metal", "sme", "ppo", "env", "fusion", "field")
OBJECTIVES = ("time_to_700", "throughput", "utilization")
SEMANTICS = ("exact", "numeric", "learning")
KINDS = ("flags", "env", "patch")
# Published Mac mini medians in ms (bench/VERIFY_UNDER_100MS.md). Used to bound
# claims and to plan. Never used as a baseline for a measured comparison.
PHASE_MS = {"train": 388.0, "verify": 280.0}
QUOTE_WINDOW = 40
# Fixed cost of any experiment: worktree, build, cooldown, A/A controls.
OVERHEAD_MINUTES = 10.0

FIELDS = {
    "slug": str, "agent": str, "title": str, "mechanism": str, "objective": str,
    "phase": str, "saving_ms": list, "estimate_basis": str, "confidence": (int, float),
    "complexity": int, "compute_minutes": (int, float), "semantics": str,
    "regressions": list, "prior_art": str, "evidence": list, "experiment": dict,
}


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def check_evidence(item, root: Path) -> list[str]:
    if not isinstance(item, dict):
        return ["evidence item is not an object"]
    kind, quote = item.get("kind"), item.get("quote")
    if not isinstance(quote, str) or len(squash(quote)) < 8:
        return [f"{kind} evidence needs a quote of at least 8 characters"]
    if kind == "web":
        if not str(item.get("url", "")).startswith("https://"):
            return ["web evidence needs an https url"]
        if not isinstance(item.get("opened"), bool):
            return ["web evidence needs opened: true or false"]
        return []
    if kind not in ("code", "artifact"):
        return [f"unknown evidence kind {kind!r}"]
    path = (root / str(item.get("path", ""))).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        return [f"no such file: {item.get('path')}"]
    text = path.read_text(errors="replace")
    where = f"{item['path']}"
    if kind == "code":
        line = item.get("line")
        if type(line) is not int or line < 1:
            return [f"{where}: code evidence needs a line number"]
        rows = text.splitlines()
        text = "\n".join(rows[max(0, line - 1 - QUOTE_WINDOW): line + QUOTE_WINDOW])
        where += f":{line}"
    if squash(quote) not in squash(text):
        return [f"{where}: quote not found: {squash(quote)[:70]!r}"]
    return []


def check(h, root: Path = ROOT) -> list[str]:
    """Every problem with one hypothesis, as strings. Empty means valid."""
    if not isinstance(h, dict):
        return ["not an object"]
    bad = [f"missing {k}" for k in FIELDS if k not in h]
    bad += [f"unknown field {k}" for k in h if k not in FIELDS]
    bad += [f"{k} has the wrong type" for k, t in FIELDS.items()
            if k in h and (not isinstance(h[k], t) or isinstance(h[k], bool))]
    if bad:
        return bad
    if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", h["slug"]):
        bad.append("slug is not kebab-case")
    for key, allowed in (("agent", AGENTS), ("objective", OBJECTIVES), ("phase", tuple(PHASE_MS)),
                         ("semantics", SEMANTICS)):
        if h[key] not in allowed:
            bad.append(f"{key} must be one of {', '.join(allowed)}")
    for key in ("title", "mechanism", "estimate_basis", "prior_art"):
        if len(squash(h[key])) < 10:
            bad.append(f"{key} is empty")
    s = h["saving_ms"]
    if len(s) != 3 or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in s):
        bad.append("saving_ms must be [low, mid, high]")
    elif not s[0] <= s[1] <= s[2]:
        bad.append("saving_ms must be ordered low <= mid <= high")
    elif h["phase"] in PHASE_MS and s[2] >= PHASE_MS[h["phase"]]:
        bad.append(f"high saving {s[2]} ms is not below the whole {h['phase']} phase, "
                   f"{PHASE_MS[h['phase']]:g} ms")
    if not 0 <= h["confidence"] <= 1:
        bad.append("confidence must be in [0, 1]")
    if not 1 <= h["complexity"] <= 5:
        bad.append("complexity must be 1 to 5")
    if not h["compute_minutes"] > 0:
        bad.append("compute_minutes must be positive")
    if not h["regressions"]:
        bad.append("list at least one possible regression")
    e = h["experiment"]
    if e.get("kind") not in KINDS:
        bad.append(f"experiment.kind must be one of {', '.join(KINDS)}")
    for key in ("change", "measure", "falsified_if"):
        if len(squash(str(e.get(key, "")))) < 5:
            bad.append(f"experiment.{key} is empty")
    if not re.search(r"\d", str(e.get("falsified_if", ""))):
        bad.append("experiment.falsified_if needs a number")
    ev = h["evidence"]
    if len(ev) < 2:
        bad.append("at least two evidence items are required")
    for item in ev:
        bad += check_evidence(item, root)
    if ev and all(isinstance(i, dict) and i.get("kind") == "web" and not i.get("opened") for i in ev):
        bad.append("unopened search snippets cannot support a hypothesis alone")
    return bad


def load(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    if not isinstance(data, list):
        raise SystemExit(f"{path}: expected a JSON array")
    return data


def check_all(items, root: Path = ROOT) -> list[str]:
    errors, seen = [], set()
    for i, h in enumerate(items):
        name = h.get("slug", f"#{i}") if isinstance(h, dict) else f"#{i}"
        errors += [f"{name}: {e}" for e in check(h, root)]
        if name in seen:
            errors.append(f"{name}: duplicate slug")
        seen.add(name)
    return errors


def priority(h) -> dict:
    """Greedy knapsack value: expected saving per M4 minute, overhead included."""
    expected = h["confidence"] * h["saving_ms"][1]
    return {"expected_ms": expected,
            "per_minute": expected / (h["compute_minutes"] + OVERHEAD_MINUTES)}


def ranked(items, rulings: dict | None = None) -> list[dict]:
    """Best value first. Hypotheses ruled out sink to the end and keep their note."""
    if rulings is None:
        rulings = json.loads(RULINGS.read_text())
    if unknown := set(rulings) - {h["slug"] for h in items}:
        raise SystemExit(f"rulings for unknown hypotheses: {', '.join(sorted(unknown))}")
    rows = []
    for h in items:
        h = {"runnable": True, "note": "", **h, "submitted_confidence": h["confidence"], **rulings.get(h["slug"], {})}
        rows.append({**h, **priority(h)})
    # Ties break on complexity then slug, so the order never depends on input order.
    return sorted(rows, key=lambda h: (not h["runnable"], -h["per_minute"], h["complexity"], h["slug"]))


def markdown(rows) -> str:
    out = ["| # | Hypothesis | Agent | Saving ms (low, mid, high) | Confidence | Expected ms | "
           "Compute min | Complexity | Semantics | Kind | Note |",
           "|---:|---|---|---:|---:|---:|---:|---:|---|---|---|"]
    for i, h in enumerate(rows, 1):
        lo, mid, hi = h["saving_ms"]
        out.append(f"| {i} | `{h['slug']}` {squash(h['title'])} | {h['agent']} | {lo:g}, {mid:g}, {hi:g} | "
                   f"{h['confidence']:.2f} | {h['expected_ms']:.1f} | {h['compute_minutes']:g} | "
                   f"{h['complexity']} | {h['semantics']} | {h['experiment']['kind']} | {h['note']} |")
    return "\n".join(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check").add_argument("files", type=Path, nargs="+")
    sub.add_parser("merge")
    sub.add_parser("rank").add_argument("--md", action="store_true")
    a = p.parse_args(argv)
    if a.cmd == "rank":
        rows = ranked(load(MERGED))
        if a.md:
            print(markdown(rows))
        else:
            for i, h in enumerate(rows, 1):
                print(f"{i:2} {h['per_minute']:6.3f} ms/min  {h['expected_ms']:6.1f} ms  "
                      f"{h['agent']:6} {h['experiment']['kind']:5} {h['slug']}{'' if h['runnable'] else '  (ruled out)'}")
        return 0
    files = a.files if a.cmd == "check" else sorted(INBOX.glob("*.json"))
    items = [h for f in files for h in load(f)]
    errors = check_all(items)
    for e in errors:
        print(e, file=sys.stderr)
    if errors:
        print(f"{len(errors)} problems in {len(items)} hypotheses", file=sys.stderr)
        return 1
    if a.cmd == "merge":
        MERGED.write_text(json.dumps(sorted(items, key=lambda h: h["slug"]), indent=1) + "\n")
    print(f"OK {len(items)} hypotheses")
    return 0


if __name__ == "__main__":
    sys.exit(main())
