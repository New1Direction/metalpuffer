"""The five benchmark programs, run to describe a machine. One command: lab.py bench."""

from __future__ import annotations

import json
import secrets
import statistics as st
import tempfile
from pathlib import Path

import adapters
import director
import evaluator as ev
import rules
from record import HERE, Lab

SUITES = json.loads((HERE / "suites.json").read_text())


def names() -> list[str]:
    return [k for k, v in SUITES.items() if isinstance(v, dict)]


def program(suite: dict, state: Path, work: Path) -> list[dict]:
    points = []
    for label, args in suite["points"].items():
        plan = {"experiment": {"runner": "program", "program": suite["program"], "arms": {a: args for a in ev.ARMS}}, "compiler": ev.compiler(), "trusted": {}}
        if suite["program"] != "memory":
            plan["experiment"]["clock"] = suite.get("clock", "wall")
        bench = ev.Bench(plan, {}, state, work)
        watch, p = ev.Watch(), bench.start("baseline")
        try:
            timed = [p.run(args) for _ in range(SUITES["repeats"] + 1)]
            idle = min(p.ping() for _ in range(SUITES["repeats"]))  # not part of the work. A GPU clock does not see it
        finally:
            seen = watch.end(uses_gpu=suite["program"] != "memory")
            p.close()
        if suite["program"] == "memory" and any(ev.memory_answer(args, r) for _, r in timed):
            raise ev.Refuse("the memory program did not do the declared work")
        if len({r["work"] for _, r in timed}) != 1:
            raise ev.Refuse(f"{label}: the work changed between calls")
        ns = [r[suite["clock"]] if "clock" in suite else t - idle for t, r in timed]
        work_done = timed[0][1]["work"]
        convert = (lambda t: work_done / t) if suite.get("rate") else (lambda t: t * suite["scale"] / suite["per"])
        warm = [convert(t) for t in ns[1:]]
        points.append({"label": label, "args": args, "value": st.median(warm), "low": min(warm), "high": max(warm), "first": convert(ns[0]), "contaminated": seen["contaminated"],
                       "native": timed[-1][1], "facts": p.facts})
    return points


def kernels(suite: dict, state: Path, work: Path) -> list[dict]:
    points, w = [], suite["workload"]
    accept = {"launches": 10, "blocks": 10, "min_speedup": 1.0}
    for label, path in suite["points"].items():
        plan = {"experiment": {"runner": "kernel", "workload": w}, "compiler": ev.compiler(), "trusted": {"baseline": True, "candidate": False}, "accept": accept, "passes": 1}
        spec = {"experiment": {"runner": "kernel", "baseline": suite["baseline"], "candidate": path}}
        if "arm_sme" in (HERE / path).read_text() and (not ev.MAC or adapters.why_blocked(spec, {})):
            points.append({"label": label, "skipped": "needs a CPU with SME"})
            continue
        bench = ev.Bench(plan, {a: (HERE / f).read_bytes() for a, f in zip(ev.ARMS, (suite["baseline"], path))}, state, work / label.replace(" ", "-"))
        plan["passes"], secret = bench.calibrate(), secrets.token_hex(32)
        s = rules.summarize([bench.launch(secret, i) for i in range(accept["launches"])], accept)
        if s["faults"]:
            raise ev.Refuse(f"{label}: {s['faults'][0]}")
        points.append({"label": label, "value": s["speedup"]["estimate"], "low": s["speedup"]["low"], "high": s["speedup"]["high"], "worst_error": s["worst_error"]["candidate"], "contaminated": s["clean"] < s["launches"]})
    return points


def run(lab: Lab, wanted: list[str]) -> int:
    evaluator, facts, wanted = ev.require_lock(), ev.facts(), wanted or names()
    if unknown := set(wanted) - set(names()):
        raise ev.Refuse(f"no suite {', '.join(sorted(unknown))}. Choose from {', '.join(names())}")
    with director.lease(lab, "machine", "benchmark suites"), adapters.swarm_lock():
        for name in wanted:
            suite = SUITES[name]
            with tempfile.TemporaryDirectory(prefix="lab-") as temp:
                try:
                    adapters.settle(lab, facts)
                    points = (kernels if suite.get("kernels") else program)(suite, lab.state, Path(temp))
                except (ev.Refuse, ev.Fault) as x:
                    print(f"\n{suite['title']}\n  not measured: {x}")
                    lab.add("suite", name=name, title=suite["title"], host=facts, evaluator=evaluator, points=[], skipped=str(x))
                    continue
            lab.add("suite", name=name, title=suite["title"], unit=suite["unit"], host=facts, evaluator=evaluator, points=points, skipped=None)
            print(f"\n{suite['title']}, {suite['unit']}")
            for p in points:
                print(f"  {p['label']:30} " + (p["skipped"] if "skipped" in p else f"{p['value']:10.4g}   {p['low']:.4g} to {p['high']:.4g}{'   disturbed' if p['contaminated'] else ''}"))
    return 0
