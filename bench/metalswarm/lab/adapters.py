"""How the laboratory reaches the rest of the repository: MetalSwarm's Breakout campaign, the
MiniGrid trainer, throughput sweeps, and the state of the machine.

Everything here except bench() for kernels and `memory` needs a Mac and has been tested only
against stand-ins for the engine.
"""

from __future__ import annotations

import contextlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import evaluator as ev
from record import ROOT, SWARM, Lab, campaign, digest

LEARNERS = ROOT / "bench/learners"


def why_blocked(spec: dict, facts: dict) -> str | None:
    x = spec["experiment"]
    if x["runner"] == "kernel" and "arm_sme.h" in "".join((ev.HERE / x[a]).read_text() for a in ev.ARMS if (ev.HERE / x[a]).exists()):
        if ev.MAC and ev.out("sysctl", "-n", "hw.optional.arm.FEAT_SME") != "1":
            return "this Mac has no SME"
    if x["runner"] == "breakout":
        ready = json.loads((SWARM / "experiments.json").read_text())
        if x["campaign"] not in ready:
            return "needs an engine patch before it can be launched"
    return None


@contextlib.contextmanager
def swarm_lock():
    """MetalSwarm's own machine-wide lock, so the older campaign runner and the laboratory never time at once."""
    if not ev.MAC:
        yield
        return
    import host

    with host.exclusive():
        yield


def preflight(lab: Lab) -> None:
    import host

    stop, note = host.preflight()
    for x in note:
        print(f"note: {x}")
    if stop:
        raise ev.Refuse("; ".join(stop))


def settle(lab: Lab, facts: dict, tries: int = 30) -> None:
    """Wait for a quiet, cool machine. Gives up rather than measure on a busy one."""
    for attempt in range(tries):
        if ev.MAC:
            import host

            s = host.state()
            if (s["thermal"] or 0) > 0 or s["memory_pressure"] not in (None, 1.0):
                lab.add("rest", reason="heat or memory pressure", state=s)
                time.sleep(60)
                continue
        cpu, wall = ev.cpu_seconds(), time.monotonic()
        time.sleep(0.1 if attempt == 0 else 1.0)
        # The clock tick is 10 ms, so a short first look allows one core's worth of noise.
        if (ev.cpu_seconds() - cpu) / (time.monotonic() - wall) / os.cpu_count() < (0.3 if attempt == 0 else ev.FOREIGN_CPU):
            return
    raise ev.Refuse("other programs keep this machine busy")


def bench(plan: dict, sources: dict, state: Path, work: Path):
    runner = plan["experiment"]["runner"]
    return {"kernel": ev.Bench, "program": ev.Bench, "population": Population, "sweep": Sweep}[runner](plan, sources, state, work)


class Engine:
    """The trainer, built from the frozen commit in its own worktree."""

    def __init__(self, plan: dict, sources: dict, state: Path, work: Path):
        self.plan, self.x, self.work, self.kernel = plan, plan["experiment"], work, False
        self.tree = work / "engine"
        campaign.git("worktree", "prune")
        campaign.git("worktree", "add", "--detach", "--force", str(self.tree), plan["commit"])
        r = subprocess.run(["make", "-j4", "metalpuffer"], cwd=self.tree, capture_output=True, text=True)
        if r.returncode:
            raise ev.Refuse(f"the engine does not build: {(r.stderr.strip().splitlines() or ['?'])[-1]}")

    def calibrate(self) -> int:
        return 1


class Population(Engine):
    """`learners` MiniGrid policies, trained and evaluated in one or more processes. An arm is a list
    of process sizes. The clock runs from the first launch to the last exit. Splitting a population
    must not change any policy, so every weight and evaluation digest has to match between the arms."""

    whole = True  # the verifier repeats whole launches

    def flags(self, seed: int, count: int) -> list[str]:
        code = ("import json,sys;import quality;r=json.load(open('configs/confirm.json'));"
                "print(json.dumps(list(map(str,quality.flags(r,int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))+quality.MARKS))))")
        r = subprocess.run([sys.executable, "-c", code, str(self.x["task"]), str(seed), str(count)], cwd=self.tree / "bench/learners", capture_output=True, text=True, check=True)
        flags = json.loads(r.stdout)
        steps = self.x["steps"]
        flags[flags.index("--steps-per-learner") + 1] = str(steps)
        marks = [m for m in map(int, flags[flags.index("--eval-at") + 1].split(",")) if m < steps] + [steps]
        flags[flags.index("--eval-at") + 1] = ",".join(map(str, marks))
        return flags

    def arm(self, name: str, seed: int) -> tuple[int, dict[int, tuple], float]:
        """(ns, {seed: digests}, mean success). Raises Fault if any policy is missing or a run reports a fault."""
        sizes, commands, at = self.x["arms"][name], [], seed
        for n in sizes:
            commands.append((n, [str(self.tree / "metalpuffer"), *self.flags(at, n), "--jsonl", "-"]))
            at += n
        outputs, start = [], time.perf_counter_ns()
        for _, command in commands:
            outputs.append(subprocess.run(command, cwd=self.tree, capture_output=True, text=True, timeout=1800))
        ns = time.perf_counter_ns() - start
        policies, success = {}, []
        for (n, _), r in zip(commands, outputs):
            rows = [json.loads(x) for x in r.stdout.splitlines()] if r.returncode == 0 else []
            last = rows[-1] if rows else {}
            if last.get("type") != "summary" or last["faults"] or last["training_decisions"] != n * self.x["steps"]:
                raise ev.Fault(name, f"a run of {n} learners failed with status {r.returncode}")
            for p in rows:
                if p["type"] == "policy" and p["steps"] == self.x["steps"]:
                    policies[p["seed"]] = p["weight_digest"], p["eval_digest"]
                    success.append(p["eval_success"])
        if len(policies) != self.x["learners"] or sum(sizes) != self.x["learners"]:
            raise ev.Fault(name, f"trained {len(policies)} distinct policies of {self.x['learners']}")
        return ns, policies, sum(success) / len(success)

    def launch(self, secret: str, index: int) -> dict:
        rng = ev.stream(secret, f"launch {index}")
        order, seed = rng.sample(ev.ARMS, 2), rng.randrange(10**8, 2 * 10**9)
        row = {"launch": index, "order": order, "seed": seed, "warm": [], "cold": None, "errors": None, "fault": None}
        watch, got = ev.Watch(), {}
        try:
            for arm in order:
                try:
                    got[arm] = self.arm(arm, seed)
                except ev.Fault as e:
                    if e.arm == "baseline":
                        raise
                    row["fault"] = str(e)  # the baseline still runs, to show that the engine works at all
        except ev.Fault as e:
            raise ev.Refuse(f"{e}. No comparison is possible") from None
        row |= watch.end(uses_gpu=False)  # the engine keeps the GPU busy itself. Thermal and swap still count
        if len(got) == 2:
            row["warm"] = [[got[a][0] for a in ev.ARMS]]
            row["cold"] = row["warm"][0]  # every launch is a fresh process
            row["success"] = {a: got[a][2] for a in ev.ARMS}
            different = sum(got["baseline"][1].get(s) != d for s, d in got["candidate"][1].items())
            if different:
                row["fault"] = f"candidate changed {different} policies"
        return row


class Sweep(Engine):
    """Sustained trainer throughput at several shapes. Explores only: it says nothing about learning."""

    def point(self, p: dict) -> dict:
        out = self.work / f"sweep-{random.randrange(10**9)}"
        out.mkdir()
        sys.path[:0] = [str(ROOT / "bench/learning"), str(ROOT / "bench/head_to_head")]
        import run_one

        args, runtime, _ = run_one.command("gpu-short", 1, out)
        args[0], args[args.index("--env-metal") + 1] = str(self.tree / "metalpuffer"), str(self.tree / "examples/puffer_breakout.metal")
        for flag, value in (("--num-envs", p["envs"]), ("--minibatches", p["minibatches"]), ("--total-steps", p["envs"] * 32 * 10**6)):
            args[args.index(flag) + 1] = str(value)
        env = {k: v for k, v in os.environ.items() if not k.startswith("MP_")} | runtime
        watch, start = ev.Watch(), time.monotonic()
        with (out / "process.log").open("w") as f:
            child = subprocess.Popen(args, cwd=self.tree, env=env, stdout=f, stderr=subprocess.STDOUT)
            with contextlib.suppress(subprocess.TimeoutExpired):
                child.wait(self.x["seconds"])
            if child.poll() is not None:
                raise ev.Refuse(f"the trainer ended early at {p}")
            child.send_signal(signal.SIGTERM)
            child.wait(30)
        wall = time.monotonic() - start
        windows = [w["sps"] for w in campaign.per_second(out / "train.jsonl")]
        shutil.rmtree(out)
        if len(windows) < 6:
            raise ev.Refuse(f"only {len(windows)} seconds of throughput at {p}")
        third = len(windows) // 3
        # The value is the last third, when a fanless machine has reached its working temperature.
        return {"point": p, "value": sorted(windows[-third:])[third // 2] / 1e6, "unit": "M decisions/s in the last third",
                "first_third": sorted(windows[:third])[third // 2] / 1e6, "windows": windows, "seconds": wall, **watch.end(uses_gpu=False)}


# Breakout time to 700, through MetalSwarm's own campaign runner

VERDICTS = {"verified": "verified", "rejected": "refuted", "inconclusive": "inconclusive", "simulated": "disputed"}


def breakout(lab: Lab, spec: dict, budget, facts: dict, set_status, say) -> dict:
    """Run or continue one campaign that holds every open Breakout hypothesis, then import its verdicts.
    They share its baseline, which costs about as much time as testing one hypothesis."""
    site = ev.site(facts)
    rows = [r for r in lab.rows("select id, spec from hypotheses where runner='breakout'") if lab.standing(r["id"], site) in ("registered", "running", "blocked")]
    slugs = {json.loads(r["spec"])["experiment"]["campaign"]: r["id"] for r in rows if why_blocked(json.loads(r["spec"]), facts) is None}
    folder = lab.state / "campaigns" / f"breakout-{campaign.git('rev-parse', '--short', 'HEAD')}"
    command = [sys.executable, str(SWARM / "campaign.py")]
    if (folder / "events.jsonl").exists():
        command += ["resume", str(folder)]
    else:
        command += ["start", str(folder), "--hours", f"{budget.left_s() / 3600:.3f}", "--only", *slugs]
    began = time.time()
    code = subprocess.run(command, cwd=ROOT).returncode
    lab.add("spend", agent=spec["agent"], resource="machine_minutes", amount=(time.time() - began) / 60, why=f"breakout campaign {folder.name}", site=site)
    if not (folder / "events.jsonl").exists():
        raise ev.Refuse(f"the Breakout campaign did not start, status {code}")
    done = import_campaign(lab, folder, slugs, facts, set_status, say)
    return done.get(spec["id"], {"status": "running", "reason": "the campaign stopped first. It continues next time"})


def import_campaign(lab: Lab, folder: Path, slugs: dict[str, str], facts: dict, set_status, say=print) -> dict:
    """Copy a finished campaign's verdicts into the journal, after its raw files have been rehashed and
    every verdict recomputed. Its log goes into the store. Its raw files stay in the campaign folder."""
    problems, site = campaign.verify(folder), ev.site(facts)
    log = campaign.Log(folder / "events.jsonl")
    key, done = lab.store.put((folder / "events.jsonl").read_bytes()), {}
    plan = log.of("created")[0]["plan"]
    for slug, hid in slugs.items():
        said = campaign.verified_by(log, slug)
        verdicts = log.of("verdict", slug=slug)
        if said not in VERDICTS or lab.standing(hid, site) in VERDICTS.values():
            continue
        row = lab.one("select * from hypotheses where id=?", hid)
        name = f"E{len(lab.journal.of('frozen')) + 1:04d}-{hid}"
        lab.add("frozen", plan={"id": name, "hypothesis": hid, "version": row["version"], "agent": row["agent"], "stage": "confirm",
                                "experiment": json.loads(row["spec"])["experiment"], "accept": {}, "sources": {}, "host": facts, "site": site, "target": ev.is_target(facts),
                                "evaluator": digest(json.dumps(plan["code"], sort_keys=True)), "commit": plan["commit"],
                                "alpha": 0.05 / plan["max_confirmations"], "commitment": log.events[0]["prev"], "campaign": folder.name})
        last = verdicts[-1]
        status = "disputed" if problems else VERDICTS[said]
        lab.add("verdict", experiment=name, hypothesis=hid, verdict="supported" if said == "verified" else VERDICTS[said],
                reason=f"{last['stage']}: {last['reason']}", numbers=last["numbers"], secret=None, artifact=key)
        lab.add("verification", experiment=name, hypothesis=hid, agent="ver-reproduction", verdict="audit failed" if problems else "confirmed" if said == "verified" else "audited",
                reason="; ".join(problems[:3]) or "raw files rehashed, every verdict recomputed, and the original evaluator replayed the audited policies", numbers={}, artifacts=[key])
        set_status(lab, hid, site, status, last["reason"])
        lab.add("note", agent=row["agent"], kind="history", hypothesis=hid, text=f"{hid}: {status}. {last['stage']}: {last['reason']}")
        done[hid] = {"status": status, "reason": last["reason"]}
        say(f"{name}: {status}, {last['reason']}")
    return done
