"""Allocates machine time, runs one experiment at a time, and gives each agent its memory back.

An experiment is a plan frozen in the journal, launches appended one by one, a verdict, and a
verification. Killing the laboratory at any point loses at most the launch in progress: the
next run finds the open plan and continues it with the same seeds.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import adapters
import evaluator as ev
import hypothesis as hy
import rules
from record import HERE, Lab, campaign, digest

VERIFIER = [sys.executable, str(HERE / "verifier.py")]
OPEN = ("registered", "running", "blocked")
RESOURCES = ("machine", "gpu", "ane", "sme", "cpu", "memory")
SECRET_SUFFIX = ".key"


class OverBudget(Exception):
    pass


# Leases

@contextlib.contextmanager
def lease(lab: Lab, resource: str, holder: str, exclusive: bool = True):
    """A hardware lease. The kernel releases the lock if the holder dies, so a crash cannot block the
    machine. Timed work takes `machine` exclusively. Builds and analysis share it, and so wait for timed work."""
    assert resource in RESOURCES
    folder = lab.state / "leases"
    folder.mkdir(exist_ok=True)
    with (folder / resource).open("w") as f:
        try:
            fcntl.flock(f, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        except OSError:
            held = lab.one("select holder, pid from leases where resource=? and released=0 order by n desc", resource)
            raise ev.Refuse(f"{resource} is leased by {held['holder'] if held else 'another process'}") from None
        if exclusive:  # nobody else can hold it now, so an open lease belongs to a process that died
            for stale in lab.rows("select n, holder from leases where resource=? and released=0", resource):
                lab.add("lease_end", lease=stale["n"], reason=f"{stale['holder']} died")
        event = lab.add("lease", resource=resource, holder=holder, pid=os.getpid(), mode="exclusive" if exclusive else "shared")
        try:
            yield
        finally:
            lab.add("lease_end", lease=event["n"], reason="released")


# Budgets

BUDGET = {"hours": 1.0, "tokens": 0, "usd": 0.0, "memory_mb": 6000, "disk_mb": 2000, "min_free_disk_mb": 5000}


class Budget:
    """Limits for one session. Checked before every launch, so none can be exceeded by more than one."""

    def __init__(self, lab: Lab, limits: dict):
        self.lab, self.limits = lab, {**BUDGET, **limits}
        self.began, self.start = time.time(), len(lab.journal.events)

    def left_s(self) -> float:
        return self.limits["hours"] * 3600 - (time.time() - self.began)

    def spent(self, resource: str) -> float:
        return sum(r["amount"] for r in self.lab.rows("select amount from spend where resource=? and n>=?", resource, self.start))

    def check(self) -> None:
        if self.left_s() <= 0:
            raise OverBudget("the time budget is spent")
        if self.lab.store.size() > self.limits["disk_mb"] * 1e6:
            raise OverBudget("the artifact store reached its disk budget")
        if shutil.disk_usage(self.lab.state).free < self.limits["min_free_disk_mb"] * 1e6:
            raise OverBudget("the disk is nearly full")
        for resource in ("tokens", "usd"):
            if self.spent(resource) > self.limits[resource]:
                raise OverBudget(f"the {resource} budget is spent")


# What the laboratory has learned about its agents

def calibration(lab: Lab, agent: str) -> dict:
    """An agent's stated confidences against its verdicts."""
    rows = lab.rows("select h.confidence, s.status from standing s join hypotheses h on h.id=s.hypothesis where h.agent=? and h.mode='confirmatory' and s.status in ('verified','supported','refuted','inconclusive')", agent)
    hits = [float(r["status"] in ("verified", "supported")) for r in rows]
    if not rows:
        return {"decided": 0, "supported": 0, "brier": None, "shift": 0.0}
    said = [r["confidence"] for r in rows]
    # How far off its confidences ran, shrunk as if it already had four well-calibrated verdicts.
    return {"decided": len(rows), "supported": int(sum(hits)), "brier": sum((p - h) ** 2 for p, h in zip(said, hits)) / len(rows),
            "shift": (sum(hits) - sum(said)) / (len(rows) + 4)}


def priority(lab: Lab, row: dict, site: str | None = None) -> dict:
    """Worth of the next experiment per minute. An outcome that is already certain teaches nothing, so
    the value of information is highest at even odds. Impact is what a true claim would be worth.
    With a site, only machine time used on that kind of machine counts against a division."""
    spec = json.loads(row["spec"])
    p = min(0.98, max(0.02, spec["confidence"] + calibration(lab, spec["agent"])["shift"]))
    impact = spec.get("impact", 0.3)
    team = {a for a, d in hy.agents().items() if d["division"] == row["division"]}
    used = sum(e["amount"] for e in lab.journal.of("spend", resource="machine_minutes") if e["agent"] in team and (site is None or e.get("site") == site))
    fair = 1 / (1 + used / 60)  # a division that has used an hour of machine time counts half
    return {"p": p, "score": impact * (p + 4 * p * (1 - p)) / 2 * fair / (spec["budget"]["minutes"] + 1)}


CRASHES = 2  # a hypothesis whose runs break the laboratory this often waits for a person


def why_blocked(lab: Lab, row: dict, facts: dict) -> str | None:
    spec, site = json.loads(row["spec"]), ev.site(facts)
    if facts["platform"] not in spec["scope"]["platforms"]:
        return f"needs {' or '.join(spec['scope']['platforms'])}, this is {facts['platform']}"
    if str(spec["experiment"].get("baseline", "")).startswith("candidates/"):
        # A slow baseline makes any candidate look fast. Only code that has beaten something here may be one.
        key = lab.journal.of("registered", version=row["version"])[0]["sources"]["baseline"]
        if not any(e["sources"].get("candidate") == key and lab.standing(e["spec"]["id"], site) == "verified" for e in lab.journal.of("registered")):
            return "its baseline is a candidate that is not verified on this kind of machine"
    crashes = lab.journal.of("crash", hypothesis=row["id"], site=site)
    if len(crashes) >= CRASHES:
        return f"it stopped the laboratory {len(crashes)} times, last with {crashes[-1]['reason']}"
    return adapters.why_blocked(spec, facts)


def queue(lab: Lab, facts: dict) -> tuple[list[dict], list[tuple[dict, str]]]:
    """(runnable hypotheses, best first) and (blocked ones, why), for the kind of machine in `facts`."""
    ready, blocked, site = [], [], ev.site(facts)
    for row in lab.rows("select * from hypotheses"):
        row["status"] = lab.standing(row["id"], site)
        if row["status"] not in OPEN:
            continue
        why = why_blocked(lab, row, facts)
        if why:
            blocked.append((row, why))
        else:
            ready.append({**row, **priority(lab, row, site)})
    return sorted(ready, key=lambda r: (r["status"] != "running", -r["score"], r["id"])), blocked


# One experiment

def freeze(lab: Lab, hid: str, facts: dict, work: Path) -> tuple[dict, dict]:
    """Fix everything a verdict will depend on, then journal it. Nothing has been launched for the record yet."""
    event = lab.journal.of("registered", version=lab.one("select version from hypotheses where id=?", hid)["version"])[0]
    spec, evaluator = event["spec"], ev.require_lock()
    code = {arm: lab.store.get(key) for arm, key in event["sources"].items()}
    confirm = spec["mode"] == "confirmatory"
    # Each kind of machine is a family of tests with its own error budget.
    target, site = ev.is_target(facts), ev.site(facts)
    family = lab.rows("select * from experiments where stage='confirm' and site=?", site)
    # A win raises later levels only if the claim was worth something: at least 2% faster.
    won = {e["experiment"] for e in lab.journal.of("verification", verdict="confirmed")}
    wins = sum(e["plan"]["id"] in won and e["plan"]["site"] == site and e["plan"]["accept"].get("min_speedup", 1) >= 1.02 for e in lab.journal.of("frozen"))
    secret = secrets.token_hex(32)
    plan = {"id": f"E{len(lab.journal.of('frozen')) + 1:04d}-{hid}", "hypothesis": hid, "version": event["version"], "agent": spec["agent"],
            "stage": "confirm" if confirm else "explore", "experiment": spec["experiment"], "accept": event["accept"], "sources": event["sources"],
            "trusted": {arm: str(spec["experiment"].get(arm, "")).startswith("baselines/") for arm in ev.ARMS},
            "host": facts, "site": site, "target": target, "evaluator": evaluator, "commit": campaign.git("rev-parse", "HEAD"),
            "compiler": ev.compiler() if spec["experiment"]["runner"] in ("kernel", "program") else None,
            "alpha": rules.test_level(len(family) + 1, wins) if confirm else None, "test_index": len(family) + 1 if confirm else None,
            "commitment": digest(bytes.fromhex(secret)), "passes": 1}
    bench = adapters.bench(plan, code, lab.state, work)  # raises Invalid before anything is frozen
    plan["objects"] = getattr(bench, "objects", {})
    if confirm and plan["objects"]:
        for e in lab.journal.of("frozen"):
            p = e["plan"]
            if p["stage"] == "confirm" and p["site"] == site and p.get("objects") == plan["objects"] and p["hypothesis"] != hid and lab.journal.of("verdict", experiment=p["id"]):
                raise ev.Invalid(f"both arms compile to the same machine code as in {p['id']}, which has a verdict")
    plan["passes"] = bench.calibrate()
    keep_secret(lab, plan["id"], secret)
    lab.add("frozen", plan=plan)
    return plan, {"bench": bench, "secret": secret}


def keep_secret(lab: Lab, experiment: str, secret: str) -> None:
    folder = lab.state / "secrets"
    folder.mkdir(mode=0o700, exist_ok=True)
    path = folder / (experiment + SECRET_SUFFIX)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        f.write(secret)


def rows_of(lab: Lab, experiment: str, kind: str = "launch") -> list[dict]:
    return [lab.store.get_json(e["artifact"]) for e in lab.journal.of("run", experiment=experiment, kind=kind)]


def set_status(lab: Lab, hid: str, site: str, status: str, why: str = "") -> None:
    if lab.standing(hid, site) != status:
        lab.add("status", hypothesis=hid, site=site, status=status, why=why)


def one_name(lab: Lab, facts: dict) -> None:
    """Refuse a record that already tested claims on this Mac under the name it had before it was a target.
    Going on would start a second error budget for the same machine."""
    old = ev.untargeted(facts)
    if ev.is_target(facts) and (n := sum(e["plan"]["site"] == old for e in lab.journal.of("frozen"))):
        raise ev.Refuse(f"this record holds {n} experiments from this Mac under its earlier name, {old}. Keep it as it is, and start a new one with --state")


def again(lab: Lab, hid: str, why: str, facts: dict | None = None) -> None:
    """Reopen a decided hypothesis on this kind of machine, because the evaluator has changed since. Only then:
    measuring again with the same instrument until the answer is welcome is not a test. The earlier
    experiment stays, and the new one uses up its own share of the error budget."""
    site = ev.site(facts or ev.facts())
    past = [e["plan"] for e in lab.journal.of("frozen") if e["plan"]["hypothesis"] == hid and e["plan"]["site"] == site]
    if not past or lab.standing(hid, site) in OPEN:
        raise ev.Refuse(f"{hid} has no verdict on {site} to repeat")
    if past[-1]["evaluator"] == ev.require_lock():
        raise ev.Refuse(f"{hid} was decided with this evaluator. `lab.py verify {past[-1]['id']}` checks it")
    set_status(lab, hid, site, "registered", why)


def run(lab: Lab, hid: str, budget: Budget, facts: dict | None = None, say=print) -> dict:
    """Take one hypothesis as far as it goes: launches, verdict, verification, lasting record."""
    facts = facts or ev.facts()
    one_name(lab, facts)
    row = lab.one("select * from hypotheses where id=?", hid)
    if not row:
        raise ev.Refuse(f"no hypothesis {hid}")
    site = ev.site(facts)
    if (now := lab.standing(hid, site)) not in OPEN:
        raise ev.Refuse(f"{hid} is already {now} on {site}")
    if why := why_blocked(lab, row, facts):
        set_status(lab, hid, site, "blocked", why)
        return {"status": "blocked", "reason": why}
    spec = json.loads(row["spec"])
    if spec["experiment"]["runner"] == "breakout":
        return adapters.breakout(lab, spec, budget, facts, set_status, say)
    begun = time.time()
    with lease(lab, "machine", hid), adapters.swarm_lock(), tempfile.TemporaryDirectory(prefix="lab-") as temp:
        try:
            result = _experiment(lab, hid, spec, budget, facts, Path(temp), say)
        finally:
            lab.add("spend", agent=spec["agent"], resource="machine_minutes", amount=(time.time() - begun) / 60, why=hid, site=site)
    return result


def _experiment(lab: Lab, hid: str, spec: dict, budget: Budget, facts: dict, work: Path, say) -> dict:
    site = ev.site(facts)
    judged = [e["plan"] for e in lab.journal.of("frozen") if e["plan"]["hypothesis"] == hid and e["plan"]["site"] == site and lab.journal.of("verdict", experiment=e["plan"]["id"])]
    last = lab.journal.of("verdict", experiment=judged[-1]["id"])[0] if judged else None
    if last and last["verdict"] != "abandoned" and not any(e["n"] > last["n"] for e in lab.journal.of("status", hypothesis=hid, site=site)):
        return finish(lab, judged[-1], spec, say)  # stopped between the verdict and its verification
    open_plan = [e["plan"] for e in lab.journal.of("frozen") if e["plan"]["hypothesis"] == hid and e["plan"]["site"] == ev.site(facts) and not lab.journal.of("verdict", experiment=e["plan"]["id"])]
    if open_plan:
        plan = open_plan[-1]
        path = lab.state / "secrets" / (plan["id"] + SECRET_SUFFIX)
        if plan["evaluator"] != ev.require_lock() or plan["host"] != facts or not path.exists():
            why = "the evaluator, the machine or the seed changed while it was interrupted"
            lab.add("verdict", experiment=plan["id"], hypothesis=hid, verdict="abandoned", reason=why, numbers={}, secret=None)
            return _experiment(lab, hid, spec, budget, facts, work, say)
        secret = path.read_text()
        bench = adapters.bench(plan, {a: lab.store.get(k) for a, k in plan["sources"].items()}, lab.state, work)
        say(f"{plan['id']}: continuing after launch {len(rows_of(lab, plan['id']))}")
    else:
        try:
            plan, open_now = freeze(lab, hid, facts, work)
        except ev.Invalid as x:
            set_status(lab, hid, site, "invalid", str(x))
            lab.add("note", agent=spec["agent"], kind="finding", hypothesis=hid, text=f"{hid} was refused before measurement: {x}. The claim itself is untested.")
            return {"status": "invalid", "reason": str(x)}
        bench, secret = open_now["bench"], open_now["secret"]
    set_status(lab, hid, site, "running")
    accept = plan["accept"]
    if plan["experiment"]["runner"] == "sweep":
        return _sweep(lab, hid, spec, plan, bench, secret, budget, say)

    for index in range(len(rows_of(lab, plan["id"])), accept["launches"]):
        budget.check()
        adapters.settle(lab, facts)
        launch = bench.launch(secret, index)
        lab.add("run", experiment=plan["id"], kind="launch", launch=index, artifact=lab.store.put_json(launch), ok=not launch["fault"],
                contaminated=launch["contaminated"], seconds=launch["wall_s"])
        if launch["fault"]:
            break  # one failure settles it
    rows = rows_of(lab, plan["id"])
    if plan["stage"] == "explore":
        verdict, reason, numbers = "observed", "", rules.summarize(rows, accept)
        s = numbers.get("speedup")
        reason = f"{s['estimate']:.4g} times as fast, 95% bounds {s['low']:.4g} to {s['high']:.4g}. Exploratory, so it supports nothing by itself" if s else "no timing"
    else:
        verdict, reason, numbers = rules.decide(rows, accept, plan["alpha"])
    if verdict == rules.SUPPORTED and accept["sustained_pairs"]:
        for index in range(len(rows_of(lab, plan["id"], "sustained")), accept["sustained_pairs"]):
            budget.check()
            adapters.settle(lab, facts)
            pair = bench.sustained(secret, index, accept["sustained_s"])
            lab.add("run", experiment=plan["id"], kind="sustained", launch=index, artifact=lab.store.put_json(pair), ok=True, contaminated=False,
                    seconds=2 * accept["sustained_s"])
        numbers["sustained_speedup"] = ev.sustained_speedup(rows_of(lab, plan["id"], "sustained"))
        if numbers["sustained_speedup"] < 1:
            verdict, reason = rules.REFUTED, f"the gain does not last: {numbers['sustained_speedup']:.3g} times as fast at the end of sustained runs"
    lab.add("verdict", experiment=plan["id"], hypothesis=hid, verdict=verdict, reason=reason, numbers=numbers, secret=secret)
    say(f"{plan['id']}: {verdict}, {reason}")
    return finish(lab, plan, spec, say)


def finish(lab: Lab, plan: dict, spec: dict, say) -> dict:
    """Verification, standing and the owner's memory. Runs again harmlessly after a stop."""
    settled, hid = lab.journal.of("verdict", experiment=plan["id"])[0], plan["hypothesis"]
    status = verdict = settled["verdict"]
    if plan["stage"] == "confirm":
        past = lab.journal.of("verification", experiment=plan["id"])
        checked = past[0] if past else verify(lab, plan["id"], say)
        if checked["verdict"] == "audit failed":
            status = "disputed"
        elif verdict == rules.SUPPORTED:
            status = {"confirmed": "verified", "not confirmed": "refuted"}.get(checked["verdict"], "supported")
    set_status(lab, hid, plan["site"], status, settled["reason"])
    lab.add("note", agent=spec["agent"], kind="history", hypothesis=hid, text=f"{hid}: {status}. {settled['reason']}. Predicted with confidence {spec['confidence']:g} on {plan['host']['chip']}.")
    return {"status": status, "reason": settled["reason"], "experiment": plan["id"], "numbers": settled["numbers"]}


def _sweep(lab, hid, spec, plan, bench, secret, budget, say) -> dict:
    points = plan["experiment"]["points"]
    for index in range(len(rows_of(lab, plan["id"])), len(points)):
        budget.check()
        point = bench.point(points[index])
        lab.add("run", experiment=plan["id"], kind="launch", launch=index, artifact=lab.store.put_json(point), ok=True, contaminated=point["contaminated"], seconds=point["wall_s"])
        say(f"{plan['id']}: {json.dumps(points[index])} -> {point['value']:.4g} {point['unit']}")
    numbers = {"points": [{"point": r["point"], "value": r["value"], "unit": r["unit"], "contaminated": r["contaminated"]} for r in rows_of(lab, plan["id"])]}
    lab.add("verdict", experiment=plan["id"], hypothesis=hid, verdict="observed", reason=f"{len(points)} points", numbers=numbers, secret=secret)
    set_status(lab, hid, plan["site"], "observed", f"{len(points)} points")
    return {"status": "observed", "reason": f"{len(points)} points", "experiment": plan["id"], "numbers": numbers}


def verify(lab: Lab, experiment: str, say=print) -> dict:
    """Hand the raw record to the verifier in a process of its own, and journal what it says."""
    plan = next(e["plan"] for e in lab.journal.of("frozen") if e["plan"]["id"] == experiment)
    verdict = lab.journal.of("verdict", experiment=experiment)[0]
    # The checker must not belong to the owner's division.
    agent = next(a for a, d in hy.agents().items() if d["division"] == "verification" and d.get("role") == "reproduction")
    if hy.agents()[plan["agent"]]["division"] == "verification":
        agent = next(a for a, d in hy.agents().items() if d["division"] == "numerics" and a != plan["agent"])
    with tempfile.TemporaryDirectory(prefix="lab-audit-") as temp:
        t = Path(temp)
        for name, value in (("plan", plan), ("verdict", {k: verdict[k] for k in ("verdict", "reason", "numbers", "secret")}), ("rows", rows_of(lab, experiment))):
            (t / f"{name}.json").write_text(json.dumps(value))
        for arm, key in plan["sources"].items():
            (t / arm).write_bytes(lab.store.get(key))
        r = subprocess.run([*VERIFIER, *(str(t / f"{n}.json") for n in ("plan", "verdict", "rows")), temp, str(lab.state)],
                           capture_output=True, text=True)
    if r.returncode:
        raise ev.Refuse(f"the verifier could not run: {(r.stderr.strip().splitlines() or ['no message'])[-1]}")
    result = json.loads(r.stdout)
    replication = result.get("replication")
    said = "audit failed" if result["audit"] else replication["verdict"] if replication else "audited"
    reason = "; ".join(result["audit"]) or (replication["reason"] if replication else "the raw record gives the same verdict")
    keep = [lab.store.put_json(replication["rows"])] if replication else []
    lab.add("verification", experiment=experiment, hypothesis=plan["hypothesis"], agent=agent, verdict=said, reason=reason,
            numbers=replication["numbers"] if replication else {}, artifacts=keep)
    say(f"{experiment}: {agent} says {said}, {reason}")
    return {"verdict": said, "reason": reason}


# The instrument's own controls

def control(lab: Lab, say=print, launches: int = 30, margin: float = 0.03) -> dict:
    """A baseline against itself. Passes only if the arms are shown to be within the margin."""
    code = (ev.BASELINES / "gemm_blas.c").read_bytes()
    accept = {"launches": launches, "blocks": 12, "min_speedup": 1.0, "min_cold_speedup": 0.0, "max_error": 118.0, "max_error_ratio": 1.5}
    facts = ev.facts()
    plan = {"experiment": {"runner": "kernel", "workload": {"op": "gemm", "m": 16, "k": 118, "n": 32, "pool": 64}}, "compiler": ev.compiler(),
            "trusted": {"baseline": True, "candidate": True}, "accept": accept, "passes": 1}
    with lease(lab, "machine", "A/A control"), adapters.swarm_lock(), tempfile.TemporaryDirectory(prefix="lab-") as temp:
        bench = ev.Bench(plan, {arm: code for arm in ev.ARMS}, lab.state, Path(temp))
        plan["passes"], secret = bench.calibrate(), secrets.token_hex(32)
        rows = [bench.launch(secret, i) for i in range(launches)]
    same, numbers = rules.equivalent(rows, margin)
    result = {"passed": same, "numbers": numbers, "margin": margin}
    lab.add("control", evaluator=ev.require_lock(), host=facts, artifacts=[lab.store.put_json(rows)], **result)
    say(f"A/A control: {'passed' if same else 'FAILED'}, {json.dumps(numbers)}")
    return result


def trusted_here(lab: Lab, facts: dict) -> bool:
    """A passed control on this machine with this evaluator."""
    now = ev.require_lock()
    past = [e for e in lab.journal.of("control") if e["evaluator"] == now and e["host"] == facts]
    return bool(past) and past[-1]["passed"]


# A campaign

def run_campaign(lab: Lab, limits: dict, only: list[str] | None = None, say=print) -> dict:
    """Run the queue until it is empty or a budget is spent. Safe to interrupt and start again."""
    facts, budget = ev.facts(), Budget(lab, limits)
    evaluator = ev.require_lock()
    lab.add("session", host=facts, target=ev.is_target(facts), limits=budget.limits, evaluator=evaluator, commit=campaign.git("rev-parse", "HEAD"))
    done, reason = [], "the queue is empty"
    awake = subprocess.Popen(["caffeinate", "-ims", "-w", str(os.getpid())]) if ev.MAC else None
    try:
        one_name(lab, facts)
        if ev.MAC:
            adapters.preflight(lab)
        if not trusted_here(lab, facts) and not control(lab, say)["passed"]:
            raise ev.Refuse("the A/A control did not pass, so no comparison on this machine can be trusted yet")
        for row, why in queue(lab, facts)[1]:
            if row["status"] != "blocked":
                set_status(lab, row["id"], ev.site(facts), "blocked", why)
        tried = set()
        while True:
            budget.check()
            ready = [r for r in queue(lab, facts)[0] if r["id"] not in tried and (not only or r["id"] in only)]
            fits = [r for r in ready if json.loads(r["spec"])["budget"]["minutes"] * 60 <= budget.left_s()]
            if ready and not fits:
                reason = f"{len(ready)} hypotheses remain, and none fits in the time left"
            if not fits:
                break
            pick = fits[0]
            tried.add(pick["id"])
            say(f"director: {pick['id']} ({pick['agent']}, score {pick['score']:.3f}, p {pick['p']:.2f})")
            try:
                done.append({"id": pick["id"], **{k: v for k, v in run(lab, pick["id"], budget, facts, say).items() if k in ("status", "reason")}})
            except ev.Refuse as x:  # this experiment cannot be trusted. Others may be
                lab.add("note", agent=pick["agent"], kind="finding", hypothesis=pick["id"], text=f"{pick['id']} stopped without a verdict: {x}")
                done.append({"id": pick["id"], "status": "stopped", "reason": str(x)})
                say(f"{pick['id']}: stopped, {x}")
            except Exception as x:  # a fault in one experiment must not end the night
                if isinstance(x, OverBudget):
                    raise
                why = f"{type(x).__name__}: {str(x)[:300]}"
                lab.add("crash", hypothesis=pick["id"], site=ev.site(facts), reason=why)
                done.append({"id": pick["id"], "status": "crashed", "reason": why})
                say(f"{pick['id']}: crashed, {why}")
    except (OverBudget, ev.Refuse) as x:
        reason = str(x)
    except KeyboardInterrupt:
        lab.add("session_end", reason="interrupted by the user", done=done, hours=(time.time() - budget.began) / 3600)
        raise
    finally:
        if awake:
            awake.terminate()
    lab.add("session_end", reason=reason, done=done, hours=(time.time() - budget.began) / 3600)
    say(f"campaign over: {reason}")
    return {"done": done, "reason": reason}


# Agents

def brief(lab: Lab, agent: str) -> str:
    """Everything an agent has accumulated, as the text it starts its next session with."""
    a = hy.agents()[agent]
    c = calibration(lab, agent)
    notes = lab.rows("select * from notes where agent=? order by n", agent)
    where = "select h.id, h.title, coalesce(group_concat(s.status || ' on ' || s.site, ', '), 'registered') as status from hypotheses h left join standing s on s.hypothesis=h.id"
    mine = lab.rows(f"{where} where h.agent=? group by h.id order by h.registered", agent)
    peers = lab.rows(f"{where} where h.division=? and h.agent<>? and s.status in ('refuted','verified','inconclusive','disputed') group by h.id", a["division"], agent)
    lines = [f"# {a['name']} ({agent})", "", f"Division: {a['division']}. {a['specialization']}", "", "Read first: " + ", ".join(f"`{p}`" for p in a["reads"]), "",
             f"Record: {c['decided']} confirmatory verdicts, {c['supported']} supported" + (f", Brier score {c['brier']:.2f}" if c["brier"] is not None else "") + ".",
             "", "## Open questions"]
    lines += [f"- (#{n['n']}) {n['body']}" for n in notes if n["kind"] == "question" and not n["closed"]] or ["- none recorded"]
    lines += ["", "## Findings and history"] + ([f"- (#{n['n']}) {n['body']}" for n in notes if n["kind"] != "question"][-40:] or ["- nothing yet"])
    lines += ["", "## Your hypotheses"] + ([f"- `{h['id']}` {h['status']}: {h['title']}" for h in mine] or ["- none"])
    lines += ["", "## What your division already settled. Do not repeat it"] + ([f"- `{h['id']}` {h['status']}: {h['title']}" for h in peers] or ["- nothing yet"])
    return "\n".join(lines) + "\n"


def seed_agents(lab: Lab) -> int:
    """Give every registered agent its opening questions, once."""
    known, added = {r["agent"] for r in lab.rows("select distinct agent from notes")}, 0
    for agent, a in hy.agents().items():
        if agent not in known:
            for q in a["questions"]:
                lab.add("note", agent=agent, kind="question", text=q)
                added += 1
    return added
