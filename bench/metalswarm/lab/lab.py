#!/usr/bin/env python3
"""The MetalSwarm research laboratory.

  lab.py bench [NAME ...]        run the benchmark programs and record what this machine does
  lab.py campaign [--hours H]    run the queue: control, experiments, verification, records
  lab.py plan                    what a campaign would run here, in order, and what is blocked
  lab.py run ID                  take one hypothesis from its frozen plan to its verdict
  lab.py register FILE ...       check hypotheses and enter them in the journal
  lab.py status                  every hypothesis and where it stands
  lab.py verify [EXPERIMENT]     check the whole record, or repeat one supported experiment
  lab.py control                 the A/A control alone
  lab.py brief AGENT             an agent's memory, as the text it starts from
  lab.py note AGENT KIND TEXT    add a finding, question, answer (--closes N) or idea to it
  lab.py think AGENT             start that agent in an isolated worktree, within a budget
  lab.py report                  rebuild the generated documents and the dashboard
  lab.py bundle EXPERIMENT       write a self-contained copy of one result
  lab.py check-bundle FILE       check such a copy without this laboratory's record
  lab.py init                    create the agents and register hypotheses/*.json
  lab.py again ID WHY            reopen a decided claim here, only if the evaluator has changed since
  lab.py withdraw ID WHY         take a claim out of the queue wherever it is undecided, on the record
  lab.py lock [WHY]              for the owner: accept the current evaluator files

The record is bench/metalswarm/lab/state unless --state names another folder.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import adapters
import director
import evaluator as ev
import hypothesis as hy
from record import HERE, ROOT, Lab


def load(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    return data if isinstance(data, list) else [data]


def register(lab: Lab, files: list[Path], pack: Path | None) -> int:
    failed = 0
    for path in files:
        base = path.resolve().parent.parent if pack else HERE
        for spec in load(path):
            try:
                e = hy.register(spec, lab, base=base, root=pack.resolve() if pack else ROOT)
                print(f"registered {spec['id']} (event {e['n']}, {e['version'][:12]})")
            except ValueError as x:
                failed += 1
                print(f"refused {spec.get('id', path.name)}:\n  " + str(x).replace("\n", "\n  "), file=sys.stderr)
    return failed


def init(lab: Lab) -> int:
    """Agents, the ideas MetalSwarm's ledger already holds for them, then hypotheses. A claim the owner
    withdrew in the committed record stays withdrawn in a new one."""
    import ledger

    print(f"{director.seed_agents(lab)} opening questions")
    known = {r["body"].split(":", 1)[0] for r in lab.rows("select body from notes where kind='idea'")}
    ideas = {h["slug"]: h for h in ledger.ranked(ledger.load(ledger.MERGED))}
    for agent, a in hy.agents().items():
        for slug in a["ideas"]:
            h = ideas[slug]
            if slug not in known:
                state = h["note"] or ("needs an engine patch" if h["experiment"]["kind"] == "patch" else "can be launched")
                lab.add("note", agent=agent, kind="idea", text=f"{slug}: {h['title']}. Estimated saving {h['saving_ms'][1]:g} ms at confidence {h['confidence']:g}. {state}")
    failed = register(lab, sorted((HERE / "hypotheses").glob("*.json")), None)
    shipped = HERE / "state/journal.jsonl"
    for e in map(json.loads, shipped.read_text().splitlines() if shipped.exists() else []):
        if e["event"] == "status" and e["status"] == "withdrawn" and lab.one("select id from hypotheses where id=?", e["hypothesis"]) and lab.standing(e["hypothesis"], e["site"]) in director.OPEN:
            director.set_status(lab, e["hypothesis"], e["site"], "withdrawn", e["why"])
            print(f"{e['hypothesis']} stays withdrawn")
    return failed


def status(lab: Lab) -> None:
    for site in dict.fromkeys([*ev.TARGETS, *(r["site"] for r in lab.rows("select distinct site from standing"))]):
        print(site)
        rows = lab.rows("select h.id, h.agent, coalesce(s.why,'') as why from hypotheses h left join standing s on s.hypothesis=h.id and s.site=?", site)
        for where, h in sorted(((lab.standing(h["id"], site), h) for h in rows), key=lambda x: (x[0], x[1]["id"])):
            print(f"  {where:12} {h['id']:34} {h['agent']:18} {h['why']}")
    n = lab.one("select (select count(*) from experiments) as e, (select count(*) from runs) as r, (select count(*) from events) as v")
    print(f"{n['e']} experiments, {n['r']} launches, {n['v']} journal events")


def plan(lab: Lab) -> None:
    facts = ev.facts()
    ready, blocked = director.queue(lab, facts)
    print(f"{facts['chip']}, {facts['model'] or facts['platform']}. " + (f"A target, {ev.site(facts)}." if ev.is_target(facts) else f"Not a target Mac. Results count for {ev.site(facts)} only."))
    total = 0.0
    for r in ready:
        minutes = json.loads(r["spec"])["budget"]["minutes"]
        total += minutes
        print(f"{r['score']:.3f}  {minutes:6.1f} min  p={r['p']:.2f}  {r['id']}  ({r['agent']})")
    print(f"{total:.0f} minutes budgeted for {len(ready)} hypotheses")
    for r, why in blocked:
        print(f"blocked  {r['id']}: {why}")


def verify(lab: Lab, experiment: str | None) -> int:
    if experiment:
        with director.lease(lab, "machine", f"verify {experiment}"):
            return director.verify(lab, experiment)["verdict"] not in ("confirmed", "audited")
    bad = lab.check()
    for e in lab.journal.of("verdict"):
        if e["verdict"] in ("supported", "refuted", "inconclusive"):
            p = next(x["plan"] for x in lab.journal.of("frozen") if x["plan"]["id"] == e["experiment"])
            if p["experiment"]["runner"] in ("kernel", "program", "population"):
                import verifier

                bad += [f"{e['experiment']}: {x}" for x in verifier.audit(p, director.rows_of(lab, e["experiment"]), e)]
    print("\n".join(bad) or f"OK {len(lab.journal.events)} events, every artifact present, every verdict recomputed")
    return bool(bad)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--state", type=Path, default=HERE / "state")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="COMMAND")
    for name in ("init", "status", "plan", "control", "report"):
        sub.add_parser(name)
    sub.add_parser("lock").add_argument("why", nargs="?", default="")
    for name in ("withdraw", "again"):
        w = sub.add_parser(name)
        w.add_argument("id")
        w.add_argument("why")
    sub.add_parser("bench").add_argument("names", nargs="*")
    c = sub.add_parser("campaign")
    for name in ("hours", "tokens", "usd", "memory_mb", "disk_mb"):
        c.add_argument(f"--{name.replace('_', '-')}", type=float, default=director.BUDGET[name])
    c.add_argument("--only", nargs="+")
    r = sub.add_parser("run")
    r.add_argument("id")
    r.add_argument("--hours", type=float, default=1.0)
    r = sub.add_parser("register")
    r.add_argument("files", type=Path, nargs="+")
    r.add_argument("--pack", type=Path, help="root of another repository whose files the evidence quotes")
    sub.add_parser("verify").add_argument("experiment", nargs="?")
    sub.add_parser("brief").add_argument("agent")
    n = sub.add_parser("note")
    n.add_argument("agent")
    n.add_argument("kind", choices=("finding", "question", "answer", "idea"))
    n.add_argument("text")
    n.add_argument("--closes", type=int)
    t = sub.add_parser("think")
    t.add_argument("agent")
    t.add_argument("--usd", type=float, default=1.0)
    t.add_argument("--model")
    b = sub.add_parser("bundle")
    b.add_argument("experiment")
    b.add_argument("--out", type=Path)
    sub.add_parser("check-bundle").add_argument("file", type=Path)
    a = p.parse_args(argv)

    if a.cmd == "check-bundle":
        import report

        return report.check_bundle(a.file)
    lab = Lab(a.state)
    try:
        if ev.MAC and a.cmd in ("bench", "run", "control"):  # a campaign checks this itself
            adapters.preflight(lab)
        if a.cmd == "lock":
            now, files = ev.evaluator_hash()
            ev.LOCK.write_text(json.dumps({"_": "Hashes of the files that decide a verdict. Only the owner changes this, with lab.py lock.", "hash": now, "files": files}, indent=1) + "\n")
            lab.add("evaluator", hash=now, files=files, why=a.why)
            print(f"locked {now[:12]}, {len(files)} files")
        elif a.cmd == "withdraw":
            open_on = [s for s in ev.TARGETS if lab.standing(a.id, s) in director.OPEN]
            if not lab.one("select id from hypotheses where id=?", a.id) or not open_on:
                raise ev.Refuse(f"{a.id} is not waiting for a target Mac")
            director.set_status(lab, a.id, open_on[0], "withdrawn", a.why)  # holds on the others too
        elif a.cmd == "again":
            director.again(lab, a.id, a.why)
        elif a.cmd == "init":
            return init(lab)
        elif a.cmd == "status":
            status(lab)
        elif a.cmd == "plan":
            plan(lab)
        elif a.cmd == "control":
            return not director.control(lab)["passed"]
        elif a.cmd == "campaign":
            director.run_campaign(lab, {k: getattr(a, k) for k in ("hours", "tokens", "usd", "memory_mb", "disk_mb")}, a.only)
        elif a.cmd == "run":
            print(json.dumps(director.run(lab, a.id, director.Budget(lab, {"hours": a.hours})), indent=1))
        elif a.cmd == "register":
            return register(lab, a.files, a.pack)
        elif a.cmd == "verify":
            return verify(lab, a.experiment)
        elif a.cmd == "brief":
            print(director.brief(lab, a.agent))
        elif a.cmd == "note":
            if a.agent not in hy.agents():
                raise ev.Refuse(f"no agent {a.agent}")
            lab.add("note", agent=a.agent, kind=a.kind, text=a.text, **({"closes": a.closes} if a.closes is not None else {}))
        elif a.cmd == "bench":
            import suites

            return suites.run(lab, a.names)
        elif a.cmd == "think":
            import researcher

            return researcher.think(lab, a.agent, a.usd, a.model)
        elif a.cmd in ("report", "bundle"):
            import report

            return report.build(lab) if a.cmd == "report" else report.bundle(lab, a.experiment, a.out)
    except (ev.Refuse, director.OverBudget) as x:
        print(f"stopped: {x}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
