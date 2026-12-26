#!/usr/bin/env python3
"""Run a bounded optimization campaign on an Apple Silicon Mac.

  campaign.py preflight              check the machine and exit
  campaign.py start DIR [options]    freeze a plan, then run it
  campaign.py resume DIR             continue after a stop, a crash or a reboot
  campaign.py status DIR             print what has been decided
  campaign.py verify DIR             rehash every raw file and recompute every verdict

The event log DIR/events.jsonl is append-only and hash-chained. Everything
else, including which hypotheses are verified, is derived from it. Order:
baseline A/A, cold and sustained baselines, then experiments by ledger rank.
Each goes through build, gates, screen, confirmation on fresh seeds, cold
launches and an audit by the unmodified evaluator. The first failure rejects it.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import shutil
import signal
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

import judge
import ledger

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPERIMENTS = HERE / "experiments.json"

DEFAULTS = {
    "hours": 24.0,          # wall clock from the first start, sleeps and restarts included
    "cooldown_s": 5.0,      # idle time before every timed launch
    "aa_pairs": 30,
    "screen_pairs": 12,
    "confirm_pairs": 160,   # README, "Why 160 pairs"
    "cold_pairs": 5,
    "audit_policies": 5,
    "sustained_s": 600,
    "max_confirmations": 8,  # the 5% error rate of the timing claim is split over these
    "min_gain_ms": 5.0,
    "min_gain_sps": 0.02,
    "aa_limit_ms": 5.0,
    "drift": 0.05,          # control slowdown against baseline that triggers a long rest
    "rest_s": 120.0,
    "max_rests": 5,         # consecutive
    "min_free_gb": 5.0,
    "first_seed": 20_000_001,
}


def fresh_seed(*folders: Path) -> int:
    """The first seed no campaign on this checkout has used, so a second campaign's seeds are new too."""
    logs = {p for f in (HERE / "runs", HERE / "lab/state/campaigns", *folders) for p in f.glob("*/events.jsonl")}
    used = [json.loads(line).get("seed", 0) for p in logs for line in p.read_bytes().rpartition(b"\n")[0].splitlines()
            if b'"event": "pair"' in line]
    return max([DEFAULTS["first_seed"] - 1, *used]) + 1


# Everything that defines the task, the score or the clock.
LOCKED = ("bench/cross-platform", "bench/head_to_head", "bench/learning", "bench/verification",
          "examples/puffer_breakout.metal", "envs", "runtime")
# What a candidate patch may touch. A scorer patch may also touch the scorer.
ENGINE_PATHS = ("src/", "shaders/")
SCORER_PATHS = tuple(f"bench/verification/{f}" for f in
                     ("worker.c", "direct.c", "policy.h", "projection.h", "sparse.h", "check.h", "build.sh"))


CODE = ("campaign.py", "judge.py", "trial.py", "host.py", "../gpu_foreign.py")


class Stop(Exception):
    """A resource limit or the deadline. The campaign can be resumed unless time ran out."""


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def locked_hash(tree: Path, skip: tuple[str, ...] = ()) -> str:
    """One hash over every tracked file that defines the task."""
    h = hashlib.sha256()
    for name in sorted(git("ls-files", "--", *LOCKED, cwd=tree).splitlines()):
        if name not in skip and (tree / name).is_file():
            h.update(f"{name}\0{sha(tree / name)}\n".encode())
    return h.hexdigest()


class Log:
    """Append-only events. Each line carries the hash of the line before it."""

    def __init__(self, path: Path):
        self.path, self.events, self.tip = path, [], "0" * 64
        if path.exists():
            text = path.read_bytes()
            whole = text[: text.rfind(b"\n") + 1]
            if whole != text:  # a power cut in the middle of a write. Its launch never counted
                path.with_name("torn-line.txt").write_bytes(text[len(whole):])
                path.write_bytes(whole)
            for i, line in enumerate(path.read_text().splitlines()):
                event = json.loads(line)
                if event["prev"] != self.tip or event["n"] != i:
                    raise SystemExit(f"{path}: line {i + 1} does not follow from the line before it")
                self.events.append(event)
                self.tip = hashlib.sha256(line.encode()).hexdigest()

    def add(self, kind: str, /, **data) -> dict:
        event = {"n": len(self.events), "t": time.time(), "event": kind, **data, "prev": self.tip}
        line = json.dumps(event, sort_keys=True, allow_nan=False)
        with self.path.open("a") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.events.append(event)
        self.tip = hashlib.sha256(line.encode()).hexdigest()
        return event

    def of(self, kind: str, /, **match) -> list[dict]:
        return [e for e in self.events if e["event"] == kind and all(e.get(k) == v for k, v in match.items())]


def verified_by(log: Log, slug: str) -> str:
    """The status of one hypothesis. Only this function can say "verified"."""
    verdicts = {e["stage"]: e["verdict"] for e in log.of("verdict", slug=slug)}
    if "rejected" in verdicts.values():
        return "rejected"
    if "inconclusive" in verdicts.values():
        return "inconclusive"
    if all(verdicts.get(s) == "passed" for s in ("confirm", "cold", "audit")):
        created = log.of("created")[0]["plan"]["host"]
        real = created.get("system") == "Darwin" and str(created.get("chip", "")).startswith("Apple M")
        aa = [e["verdict"] for e in log.of("verdict", stage="aa")]
        return "verified" if real and aa == ["passed"] else "simulated"
    return "running" if verdicts or log.of("launch", slug=slug) or log.of("build", slug=slug) else "queued"


class Mac:
    """Builds and launches on this machine."""

    def __init__(self, folder: Path, plan: dict):
        import host  # macOS only

        self.host, self.folder, self.plan = host, folder, plan

    def state(self) -> dict:
        return self.host.state()

    def _run(self, cmd, cwd: Path, log: Path, timeout: float = 3600) -> None:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as f:
            f.write(f"$ {' '.join(map(str, cmd))}\n")
            f.flush()
            subprocess.run(list(map(str, cmd)), cwd=cwd, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=timeout)

    def tree(self, name: str, experiment: dict | None, scorer: bool) -> Path:
        """An isolated worktree at the frozen commit, patched and built."""
        path, log = self.folder / "trees" / name, self.folder / "logs" / f"build-{name}.log"
        self.drop(name)
        git("worktree", "add", "--detach", str(path), self.plan["commit"])
        patch = (experiment or {}).get("patch")
        if patch:
            if sha(HERE / patch) != experiment["patch_sha256"]:
                raise Stop(f"{patch} changed since the plan was frozen")
            git("apply", "--index", str(HERE / patch), cwd=path)
            allowed = ENGINE_PATHS + (SCORER_PATHS if experiment["phase"] == "verify" else ())
            if bad := [f for f in git("diff", "--cached", "--name-only", cwd=path).splitlines()
                       if not f.startswith(allowed)]:
                raise ValueError(f"the patch touches locked files: {', '.join(bad)}")
        # The published recipe's build. It compiles the shaders at run time.
        self._run(["make", "-j4", "metalpuffer"], path, log)
        if scorer:
            self._run(["bash", "bench/verification/build.sh"], path, log)
        return path

    def drop(self, name: str) -> None:
        path = self.folder / "trees" / name
        if path.exists():
            subprocess.run(["git", "worktree", "remove", "--force", str(path)], cwd=ROOT, check=True, capture_output=True)

    def gates(self, tree: Path, name: str) -> None:
        """Gradients, engine tests and the frozen 30M-transition environment parity test."""
        log = self.folder / "logs" / f"gates-{name}.log"
        for flag in ("--test-grad", "--test-env"):
            self._run([tree / "metalpuffer", flag], tree, log)
        self._run(["bash", "bench/learning/build_gate.sh"], tree, log)
        report = self.folder / "gates" / name
        while report.exists():  # an interrupted attempt keeps its files
            report = report.with_name(report.name + "+")
        self._run([sys.executable, "bench/learning/gate.py", report], tree, log)

    def launch(self, tree: Path, scorer: Path, seed: int, experiment: dict | None, out: Path) -> dict:
        """One cooled, watched launch. A failed launch is a row, not an exception."""
        out.parent.mkdir(parents=True, exist_ok=True)
        spec = out.with_name(out.name + ".spec.json")
        overrides = {k: (experiment or {}).get(k, {}) for k in ("flags", "env")}
        spec.write_text(json.dumps({"tree": str(tree), "scorer": str(scorer), "seed": seed, **overrides}))
        if not self.host.wait_for_quiet():
            raise Stop("another process keeps using the GPU")
        time.sleep(self.plan["cooldown_s"])
        before, state, t = self.host.gpu_foreign.snapshot(), self.host.state(), time.time()
        with out.with_name(out.name + ".log").open("w") as f:
            # trial.py limits the trainer to 600 s and the scorer to 1500 s and stops them itself.
            r = subprocess.run([sys.executable, str(HERE / "trial.py"), str(spec), str(out)], stdout=f, stderr=subprocess.STDOUT)
        share = self.host.foreign(before, self.host.gpu_foreign.snapshot(), time.time() - t)
        after = self.host.state()
        noisy = (share["percent"] is None or share["percent"] > self.host.QUIET_DURING or (after["thermal"] or 0) > 0
                 or (after["swap_mb"] or 0) - (state["swap_mb"] or 0) > self.host.SWAP_GROWTH_MB)
        return {**read_row(out, r.returncode), "contaminated": noisy, "foreign_gpu": share, "before": state, "after": after}

    def audit(self, out: Path, seed: int) -> bool:
        """The unmodified single-process evaluator on the same policy, byte for byte."""
        code = ("import sys, tempfile; from pathlib import Path; sys.path.insert(0, sys.argv[1]); import oracle\n"
                "f = Path(sys.argv[2])\n"
                "with tempfile.TemporaryDirectory() as t:\n"
                "    try: oracle.reference('mpw:' + str(f / 'net.mpw'), int(sys.argv[3]) + oracle.OFFSET, Path(t) / 'original.csv.gz',"
                " candidate=f / 'episodes.csv.gz')\n"
                "    except ValueError as x: print('DIFFERS' if 'bytes differ' in str(x) else x)\n"
                "    else: print('IDENTICAL')\n")
        r = subprocess.run([sys.executable, "-c", code, str(self.folder / "trees/control/bench/verification"), str(out.resolve()), str(seed)],
                           capture_output=True, text=True)
        out.with_name(out.name + ".audit.log").write_text(r.stdout + r.stderr)
        answer = r.stdout.strip().splitlines()[-1:]
        if answer not in (["IDENTICAL"], ["DIFFERS"]):
            raise Stop(f"the audit could not run: {out.name}.audit.log")
        return answer == ["IDENTICAL"]

    def sustained(self, tree: Path, experiment: dict | None, seconds: float, out: Path) -> dict:
        """The frontier shape trained back to back for minutes, with the GPU sampled once a second."""
        sys.path.insert(0, str(ROOT / "bench/learning"))
        import run_one
        import trial

        out.mkdir(parents=True)
        args, runtime, _ = run_one.command("gpu-short", 1, out)
        flags = {k: v for k, v in (experiment or {}).get("flags", {}).items() if k != "--lr-total-steps"}
        args, runtime, _ = trial.override(args, runtime, {**flags, "--total-steps": trial.BATCH * 4_000_000},
                                          (experiment or {}).get("env", {}))
        args[0], args[args.index("--env-metal") + 1] = str(tree / "metalpuffer"), str(tree / "examples/puffer_breakout.metal")
        env = {k: v for k, v in os.environ.items() if not k.startswith("MP_")} | runtime
        with (out / "process.log").open("w") as f, self.host.Sampler() as sampler:
            p = subprocess.Popen(args, cwd=tree, env=env, stdout=f, stderr=subprocess.STDOUT)
            early = None
            try:
                early = p.wait(seconds)
            except subprocess.TimeoutExpired:
                p.send_signal(signal.SIGTERM)
                p.wait(30)
            finally:
                if p.poll() is None:
                    p.kill()
        raw = out / "train.jsonl"
        windows = per_second(raw)
        with raw.open("rb") as a, gzip.open(out / "train.jsonl.gz", "wb") as b:
            shutil.copyfileobj(a, b)
        raw.unlink()
        (out / "sustained.json").write_text(json.dumps({"windows": windows, "samples": sampler.rows}))
        return {"ended_early": early, "files": {f.name: sha(f) for f in (out / "sustained.json", out / "train.jsonl.gz")}}


def per_second(raw: Path) -> list[dict]:
    """Decisions per second in one-second windows of the native log."""
    rows, last = [], (0.0, 0)
    with raw.open() as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                break  # the line cut by the stop signal
            if r["elapsed_s"] - last[0] >= 1.0:
                rows.append({"t_s": r["elapsed_s"], "sps": (r["steps"] - last[1]) / (r["elapsed_s"] - last[0])})
                last = (r["elapsed_s"], r["steps"])
    return rows


RAW = ("result.json", "train.jsonl", "episodes.csv.gz", "net.mpw", "command.json", "process.log")


def read_row(out: Path, code: int) -> dict:
    """What one launch measured, from its own files."""
    files = {f: sha(out / f) for f in RAW if (out / f).is_file()}
    if code or "result.json" not in files:
        return {"ok": False, "error": f"exit {code}", "files": files}
    r = json.loads((out / "result.json").read_text())
    log = [json.loads(x) for x in (out / "train.jsonl").read_text().splitlines()]
    a, b, c = r["ticks"]
    split = {k: st.median(x[k] for x in log[10:]) for k in ("rollout_ms", "gae_ms", "train_ms", "sync_ms")}
    return {"ok": True, "score": r["score"], "train_s": (b - a) / 1e9, "verify_s": (c - b) / 1e9, "total_s": (c - a) / 1e9,
            "engine_s": r["engine_s"], "sps": r["sps"], "mpw_sha256": r["mpw_sha256"], "episode_sha256": r["episode_sha256"],
            "phase_ms": split, "files": files}


class Campaign:
    def __init__(self, folder: Path, machine=None):
        self.folder, self.log = folder, Log(folder / "events.jsonl")
        self.plan = self.log.of("created")[0]["plan"]
        self.machine = machine or Mac(folder, self.plan)
        self.deadline = self.log.events[0]["t"] + self.plan["hours"] * 3600
        self.control = folder / "trees/control"

    # Resource limits

    def check(self) -> None:
        """Called before every pair."""
        if time.time() >= self.deadline:
            raise Stop("the time budget is spent")
        if shutil.disk_usage(self.folder).free < self.plan["min_free_gb"] * 1e9:
            raise Stop("disk space is low")
        for _ in range(self.plan["max_rests"]):
            s = self.machine.state()
            hot, full = (s["thermal"] or 0) > 0, s["memory_pressure"] not in (None, 1.0)
            if not (hot or full or self.slow()):
                return
            self.log.add("rest", state=s, reason="thermal pressure" if hot else "memory pressure" if full else "control drift")
            time.sleep(self.plan["rest_s"])
        # Paired, interleaved arms survive slow drift. Heat and paging do not.
        s = self.machine.state()
        if (s["thermal"] or 0) > 0 or s["memory_pressure"] not in (None, 1.0):
            raise Stop("the machine did not recover after resting")

    def slow(self) -> bool:
        """The latest control launches against the baseline, once per eight launches."""
        base = [e["row"]["total_s"] for e in self.log.of("launch", stage="aa") if e["row"]["ok"]]
        recent = [e for e in self.log.of("launch", arm="control") if e["stage"] in ("screen", "confirm") and e["row"]["ok"]][-8:]
        if len(base) < 8 or len(recent) < 8 or self.log.of("rest") and self.log.of("rest")[-1]["n"] > recent[0]["n"]:
            return False
        return st.median(e["row"]["total_s"] for e in recent) > (1 + self.plan["drift"]) * st.median(base)

    # Launches

    def next_seed(self) -> int:
        return max([self.plan["first_seed"] - 1] + [e["seed"] for e in self.log.of("pair")]) + 1

    def rows(self, slug: str, stage: str) -> list[dict]:
        """Complete pairs only. A pair cut by a crash keeps its files and its seed is never reused."""
        got = [{"arm": e["arm"], "seed": e["seed"], **e["row"]} for e in self.log.of("launch", slug=slug, stage=stage)]
        seeds = [r["seed"] for r in got]
        return [r for r in got if seeds.count(r["seed"]) == 2]

    def collect(self, slug: str, stage: str, experiment: dict | None, trees, count: int, exact: bool = False) -> bool:
        """Launch pairs until `count` are clean, or half as many again have run in this session. Only noise from
        outside adds pairs, never a result. False as soon as a pair rejects the candidate outright. `trees` maps each
        arm to its engine, or is a function that builds a fresh pair."""
        before = len(self.rows(slug, stage)) // 2
        while True:
            rows = self.rows(slug, stage)
            if judge.broken(rows, exact):
                return False
            clean = sum(not a["contaminated"] and not b["contaminated"] for a, b in judge.pairs(rows))
            if clean >= count or len(rows) // 2 - before >= 1.5 * count:
                return True
            engines = trees() if callable(trees) else trees
            self.check()
            self.pair(slug, stage, experiment, engines)

    def pair(self, slug: str, stage: str, experiment: dict | None, trees: dict[str, Path]) -> None:
        seed = self.next_seed()
        order = ["control", "candidate"]
        random.Random(f"{self.plan['commit']}{seed}").shuffle(order)
        self.log.add("pair", slug=slug, stage=stage, seed=seed, order=order)
        for arm in order:
            e = experiment if arm == "candidate" else None
            # The control's scorer judges both arms, unless the scorer is the change under test.
            judge_tree = trees["candidate"] if e and e.get("phase") == "verify" else self.control
            out = self.folder / "raw" / slug / stage / f"{seed}-{arm}"
            row = self.machine.launch(trees[arm], judge_tree / "bench/verification/build/verify", seed, e, out)
            self.log.add("launch", slug=slug, stage=stage, arm=arm, seed=seed, path=str(out.relative_to(self.folder)), row=row)

    def verdict(self, slug: str, stage: str, result: tuple[str, str, dict]) -> str:
        if not self.log.of("verdict", slug=slug, stage=stage):
            self.log.add("verdict", slug=slug, stage=stage, verdict=result[0], reason=result[1], numbers=result[2])
            print(f"{slug} {stage}: {result[0]}, {result[1]}", flush=True)
        return self.log.of("verdict", slug=slug, stage=stage)[0]["verdict"]

    def floor(self, h: dict) -> float:
        """The smallest gain worth having: the hypothesis' own low estimate, or the campaign minimum."""
        if h["objective"] == "throughput":
            return self.plan["min_gain_sps"] * st.median(e["row"]["sps"] for e in self.log.of("launch", stage="aa") if e["row"]["ok"])
        return max(self.plan["min_gain_ms"], h["saving_ms"][0]) / 1000

    def lock(self, tree: Path, skip: tuple[str, ...] = ()) -> None:
        want = self.plan["locked"] if not skip else locked_hash(self.control, skip)
        if locked_hash(tree, skip) != want:
            raise Stop(f"{tree.name}: environment, evaluator or clock files changed")

    # Stages

    def baseline(self) -> None:
        if not self.control.exists() or not self.log.of("build", slug="control"):
            self.machine.tree("control", None, scorer=True)
            self.log.add("build", slug="control")
        self.lock(self.control)
        if not self.log.of("verdict", slug="baseline", stage="gates"):
            try:
                self.machine.gates(self.control, "control")
                self.verdict("baseline", "gates", ("passed", "gradients, engine tests and environment parity", {}))
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as x:
                raise Stop(f"the unchanged engine does not pass its own gates here, see logs/gates-control.log: {x}") from None
        if not self.log.of("verdict", stage="aa"):
            twin = self.machine.tree("aa", None, scorer=False)
            self.collect("baseline", "aa", None, {"control": self.control, "candidate": twin}, self.plan["aa_pairs"], exact=True)
            self.machine.drop("aa")
            result = judge.aa(self.rows("baseline", "aa"), self.plan["aa_limit_ms"] / 1000, judge.planned(self.plan["aa_pairs"]))
            if result[0] == "inconclusive":
                raise Stop(f"the A/A control is too noisy ({result[1]}). Quiet the machine and resume")
            self.verdict("baseline", "aa", result)
        if self.log.of("verdict", stage="aa")[0]["verdict"] != "passed":
            raise Stop("the A/A control failed, so no comparison on this machine can be trusted yet")
        self.cold("baseline", None)
        self.sustained("baseline", self.control, None)

    def cold(self, slug: str, experiment: dict | None) -> list[dict]:
        """First launch of a fresh build, with the build outside the clock."""
        def fresh() -> dict[str, Path]:
            trees = {"control": self.machine.tree("cold-control", None, False),
                     "candidate": self.machine.tree("cold-candidate", experiment, bool(experiment) and experiment["phase"] == "verify")}
            time.sleep(self.plan["rest_s"])  # two compiles heat a fanless machine
            return trees

        self.collect(slug, "cold", experiment, fresh, self.plan["cold_pairs"])
        for name in ("cold-control", "cold-candidate"):
            self.machine.drop(name)
        return self.rows(slug, "cold")

    def sustained(self, slug: str, tree: Path, experiment: dict | None) -> None:
        if self.log.of("sustained", slug=slug) or not self.plan["sustained_s"]:
            return
        self.check()
        out = self.folder / "raw" / slug / f"sustained-{len(self.log.events)}"
        result = self.machine.sustained(tree, experiment, self.plan["sustained_s"], out)
        self.log.add("sustained", slug=slug, path=str(out.relative_to(self.folder)), **result)
        time.sleep(self.plan["rest_s"])

    def experiment(self, h: dict, e: dict) -> None:
        slug, e = h["slug"], {**e, "phase": h["phase"]}
        tree = self.control
        if e.get("patch"):
            tree = self.folder / "trees" / slug
            if not tree.exists() or not self.log.of("build", slug=slug):
                try:
                    tree = self.machine.tree(slug, e, scorer=h["phase"] == "verify")
                    self.lock(tree, SCORER_PATHS if h["phase"] == "verify" else ())
                    self.machine.gates(tree, slug)
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError) as x:
                    self.verdict(slug, "gates", ("rejected", f"build or gate failed: {x}", {}))
                    return
                self.log.add("build", slug=slug, patch=sha(HERE / e["patch"]))
                self.verdict(slug, "gates", ("passed", "gradients, engine tests and environment parity", {}))
        trees = {"control": self.control, "candidate": tree}
        exact, floor = h["semantics"] == "exact", self.floor(h)
        alpha = 0.05 / self.plan["max_confirmations"]

        n = self.plan["screen_pairs"]
        if not self.log.of("verdict", slug=slug, stage="screen"):
            self.collect(slug, "screen", e, trees, n, exact)
        if self.verdict(slug, "screen", judge.screen(self.rows(slug, "screen"), h, floor, judge.planned(n))) != "advance":
            return
        n = self.plan["confirm_pairs"]
        if not self.log.of("pair", slug=slug, stage="confirm") and \
                len({x["slug"] for x in self.log.of("pair", stage="confirm")}) >= self.plan["max_confirmations"]:
            self.verdict(slug, "confirm", ("inconclusive", "the plan's number of confirmations is used up", {}))
            return
        # One look halfway, which can only reject.
        if not self.log.of("verdict", slug=slug, stage="half"):
            self.collect(slug, "confirm", e, trees, n // 2, exact)
        if self.verdict(slug, "half", judge.screen(self.rows(slug, "confirm"), h, floor, judge.planned(n // 2))) != "advance":
            return
        if not self.log.of("verdict", slug=slug, stage="confirm"):
            self.collect(slug, "confirm", e, trees, n, exact)
        if self.verdict(slug, "confirm", judge.confirm(self.rows(slug, "confirm"), h, floor, alpha, judge.planned(n))) != "passed":
            return
        if self.verdict(slug, "cold", judge.cold(self.cold(slug, e), h["objective"], judge.planned(self.plan["cold_pairs"]))) != "passed":
            return
        if not self.log.of("verdict", slug=slug, stage="audit"):
            picks = [x for x in self.log.of("launch", slug=slug, stage="confirm", arm="candidate")][: self.plan["audit_policies"]]
            bad = [x["seed"] for x in picks if not self.machine.audit(self.folder / x["path"], x["seed"])]
            self.verdict(slug, "audit", ("rejected", f"the original evaluator disagrees on seeds {bad}", {}) if bad else
                         ("passed", f"the original evaluator reproduced {len(picks)} episode files", {}))
        self.sustained(slug, tree, e)

    def run(self) -> None:
        self.log.add("run", resumed=bool(self.log.of("run")))
        try:
            self.baseline()
            for slug in self.plan["order"]:
                if verified_by(self.log, slug) in ("queued", "running"):
                    self.experiment(self.plan["hypotheses"][slug], self.plan["experiments"][slug])
                    if self.plan["experiments"][slug].get("patch"):
                        self.machine.drop(slug)
            self.log.add("finished")
        except Stop as x:
            self.log.add("stopped", reason=str(x))
            print(f"stopped: {x}", flush=True)
        except KeyboardInterrupt:
            self.log.add("stopped", reason="interrupted by the user")
            raise


def make_plan(host_facts: dict, only: list[str] | None = None, **options) -> dict:
    """Everything a verdict depends on, fixed before the first launch."""
    runnable = {k: v for k, v in json.loads(EXPERIMENTS.read_text()).items() if not k.startswith("_")}
    rows = [h for h in ledger.ranked(ledger.load(ledger.MERGED)) if h["slug"] in runnable and h["runnable"]]
    if only is not None:  # an empty list measures the baseline alone
        if missing := set(only) - {h["slug"] for h in rows}:
            raise SystemExit(f"not runnable: {', '.join(sorted(missing))}")
        rows = [h for h in rows if h["slug"] in only]
    return {**DEFAULTS, **options, "commit": git("rev-parse", "HEAD"), "locked": locked_hash(ROOT), "host": host_facts,
            "code": {f: sha(HERE / f) for f in CODE},
            "order": [h["slug"] for h in rows], "hypotheses": {h["slug"]: h for h in rows},
            "experiments": {h["slug"]: {**runnable[h["slug"]], **({"patch_sha256": sha(HERE / runnable[h["slug"]]["patch"])}
                            if "patch" in runnable[h["slug"]] else {})} for h in rows}}


def create(folder: Path, plan: dict) -> None:
    folder.mkdir(parents=True)
    Log(folder / "events.jsonl").add("created", plan=plan)


def status(folder: Path) -> str:
    log = Log(folder / "events.jsonl")
    plan, lines = log.of("created")[0]["plan"], []
    for slug in ["baseline", *plan["order"]]:
        verdicts = ", ".join(f"{e['stage']} {e['verdict']}: {e['reason']}" for e in log.of("verdict", slug=slug))
        lines.append(f"{'baseline' if slug == 'baseline' else verified_by(log, slug):12} {slug}  {verdicts}")
    stops = [e["reason"] for e in log.of("stopped")]
    return "\n".join(lines + [f"{len(log.of('launch'))} launches, {len(log.of('rest'))} rests" + (f", last stop: {stops[-1]}" if stops else "")])


def verify(folder: Path) -> list[str]:
    """Problems found by rehashing raw files, rereading rows and recomputing verdicts."""
    c = Campaign(folder, machine=object())
    bad = []
    for e in c.log.of("launch") + c.log.of("sustained"):
        files = e["row"]["files"] if e["event"] == "launch" else e["files"]
        for name, want in files.items():
            path = folder / e["path"] / name
            if not path.is_file() or sha(path) != want:
                bad.append(f"{e['path']}/{name}: missing or changed")
        if e["event"] == "launch" and e["row"]["ok"] and not bad:
            now = read_row(folder / e["path"], 0)
            bad += [f"{e['path']}: {k} differs from the raw files" for k in now if now[k] != e["row"][k]]
    plan, need = c.plan, judge.planned
    alpha = 0.05 / plan["max_confirmations"]
    for e in c.log.of("verdict"):
        slug, stage, h = e["slug"], e["stage"], plan["hypotheses"].get(e["slug"])
        # The rows a verdict saw are the first ones of its stage, in the order they ran.
        rows = c.rows(slug, "confirm" if stage == "half" else stage)[: 2 * e["numbers"].get("pairs", 0)]
        if not rows:
            continue
        if stage == "aa":
            now = judge.aa(rows, plan["aa_limit_ms"] / 1000, need(plan["aa_pairs"]))
        elif stage == "screen":
            now = judge.screen(rows, h, c.floor(h), need(plan["screen_pairs"]))
        elif stage == "half":
            now = judge.screen(rows, h, c.floor(h), need(plan["confirm_pairs"] // 2))
        elif stage == "confirm":
            now = judge.confirm(rows, h, c.floor(h), alpha, need(plan["confirm_pairs"]))
        else:
            now = judge.cold(rows, h["objective"], need(plan["cold_pairs"]))
        if now[0] != e["verdict"] or json.loads(json.dumps(now[2])) != e["numbers"]:
            bad.append(f"{slug} {stage}: the raw rows give {now[0]}, the log says {e['verdict']}")
    return bad


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("preflight", "start", "resume", "status", "verify"))
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--hours", type=float, default=DEFAULTS["hours"])
    p.add_argument("--only", nargs="+", metavar="SLUG", help="run these hypotheses only")
    p.add_argument("--baseline-only", action="store_true", help="gates, A/A control, cold and sustained runs of the unchanged engine")
    p.add_argument("--battery", action="store_true", help="allow running without the charger")
    a = p.parse_args()
    if a.cmd != "preflight" and a.folder is None:
        p.error(f"{a.cmd} needs a folder")
    if a.cmd == "status":
        print(status(a.folder))
        return 0
    if a.cmd == "verify":
        problems = verify(a.folder.resolve())
        print("\n".join(problems) or "OK raw files and verdicts agree")
        return bool(problems)
    import host

    stop, note = host.preflight(a.battery)
    for x in note:
        print(f"note: {x}")
    for x in stop:
        print(f"cannot start: {x}")
    if stop or a.cmd == "preflight":
        return bool(stop)
    folder = a.folder.resolve()
    with host.exclusive():
        if a.cmd == "start":
            # The laboratory's own journal grows while it runs and is no part of the engine.
            if dirty := git("status", "--porcelain", "--untracked-files=no", "--", ":/", ":(top,exclude)bench/metalswarm/lab/state"):
                raise SystemExit(f"commit or stash first, a campaign runs a commit:\n{dirty}")
            create(folder, make_plan(host.facts(), [] if a.baseline_only else a.only, hours=a.hours, first_seed=fresh_seed(folder.parent)))
        campaign = Campaign(folder)
        if changed := [f for f, want in campaign.plan["code"].items() if sha(HERE / f) != want]:
            raise SystemExit(f"{', '.join(changed)} changed since this campaign started. Start a new one")
        if locked_hash(ROOT) != campaign.plan["locked"]:
            raise SystemExit("environment, evaluator or clock files changed since this campaign started")
        # Keeps the Mac awake for as long as this process lives.
        awake = subprocess.Popen(["caffeinate", "-ims", "-w", str(os.getpid())])
        try:
            campaign.run()
        finally:
            awake.terminate()
    print(status(folder))
    return 0


if __name__ == "__main__":
    sys.exit(main())
