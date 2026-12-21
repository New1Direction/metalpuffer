#!/usr/bin/env python3
"""Isolated FlashPPO controls. Build and run in a new scratch directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from random import Random
import re
import shlex
import subprocess
import tempfile
import time
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PINS = {
    "before": "77bf9b61142ba41c947d04859e01f04006e5091d",
    "after": "2f416582bbbc2fb97e7577a619ef599a8506b1ba",
}
ENGINE = ["Makefile", "src", "shaders", "examples", "envs", "runtime"]
RECIPE = ["make", "-j4", "metalpuffer"]
KINDS = ("shipping", "diagnostic")
LIMIT = 600


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read(f):
    return json.loads(f.read_text())


def save(f, data):
    with f.open("x") as out:
        json.dump(data, out, sort_keys=True, indent=2)
        out.write("\n")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def flags(game):
    text = (ROOT / "bench/bench.sh").read_text()
    old = git("show", PINS["before"] + ":bench/bench.sh")
    require(old == text.encode(), "changed benchmark commands")
    return shlex.split(re.search(rf'^\s*{game}\) echo "([^"]+)"', text, re.M)[1])


def schedule(kind, setup):
    # Seeds allocated once. The unit of randomization is the adjacent pair.
    trace = kind == "diagnostic"
    rng = Random(610302 if trace else 610301)
    start, count = (267000, 24) if trace else (266000, 48)
    seeds = [start] if setup else list(range(start + 1, start + count + 1))
    rng.shuffle(seeds)
    games = ["B"] if trace else ["A", "B"]
    first = {game: (["before"] if setup else list(PINS) * (count // 2)) for game in games}
    for labels in first.values():
        rng.shuffle(labels)
    runs = []
    for i, seed in enumerate(seeds):
        for game in rng.sample(games, len(games)):
            side = first[game][i]
            for source in [side, other(side)] if trace else [side]:
                label = f"{game}-{seed}" + ("-" + source if trace else "")
                runs.append(dict(label=label, seed=seed, game=game, first=source))
    return runs


def other(side):
    return "after" if side == "before" else "before"


def clean(s, root, tmp=None):
    if tmp is not None:
        s = s.replace(str(tmp), "$PAIR")
    return s.replace(str(root), "$WORK").replace(str(ROOT), "$REPO").replace(str(Path.home()), "$HOME")


def make(root, kind):
    trace = kind == "diagnostic"
    folder = root / "build" / kind
    folder.mkdir(parents=True, exist_ok=False)
    evidence = root / "evidence" / ("build-" + kind)
    evidence.mkdir(parents=True, exist_ok=False)
    for side, ref in PINS.items():
        base = folder / side
        base.mkdir()
        subprocess.run(
            ["tar", "xf", "-"], input=git("archive", ref, "--", *ENGINE), cwd=base, check=True
        )
        if trace:
            from instrument import patch

            patch(base)
        src = {p.relative_to(base).as_posix(): sha(p) for p in sorted(base.rglob("*")) if p.is_file()}
        run = subprocess.run(
            RECIPE, cwd=base, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600
        )
        (evidence / (side + ".log")).write_text(clean(run.stdout, root))
        run.check_returncode()
        save(
            evidence / (side + ".json"),
            dict(pin=ref, command=RECIPE, binary=sha(base / "metalpuffer"), sources=src),
        )
        print(kind, side, sha(base / "metalpuffer"), flush=True)


def commands(spec, trace):
    seed, game = spec["seed"], spec["game"]
    base = flags(game) + ["--seed", str(seed), "--log", "train.jsonl"]
    if trace:
        base += ["--save", "native.ck", "--export-infer", "net.mpw"]
    return base


def evaluate(seed):
    return [
        "--env-metal",
        "examples/gpu_duel_arena.metal",
        "--self-play",
        "--eval",
        "native.ck",
        "--num-envs",
        "128",
        "--episodes",
        "1024",
        "--stochastic",
        "--seed",
        str(seed + 7000000),
        "--no-tui",
    ]


def invoke(root, tmp, kind, side, args, mode):
    home = root / "build" / kind / side
    out = tmp / side
    env = {
        k: v for k, v in os.environ.items() if not k.startswith(("MP_", "H2H_", "STUDY_", "REPLAY_"))
    }
    env["MP_NO_PSO_CACHE"] = "1"
    if kind == "diagnostic":
        env.update(REPLAY_SCHEDULE=str(tmp / "schedule"), REPLAY_OUTPUT=str(out), REPLAY_MODE=mode)
    actual = [str(out / x) if x in ("train.jsonl", "native.ck", "net.mpw") else x for x in args]
    target = "eval.out" if mode == "eval" else "train.out"
    with (out / target).open("x") as log:
        start = time.monotonic_ns()
        try:
            rc = subprocess.run(
                [str(home / "metalpuffer"), *actual],
                cwd=home,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=LIMIT,
            ).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
        stop = time.monotonic_ns()
    text = (out / target).read_text(errors="replace")
    (out / target).write_text(clean(text, root, tmp))
    return dict(side=side, mode=mode, kind=kind, args=args, start=start, stop=stop, rc=rc)


def pair(root, output, kind, spec):
    trace = kind == "diagnostic"
    first = spec["first"]
    order = [first, other(first)]
    calls = []
    failures = []
    with tempfile.TemporaryDirectory(dir=root) as d:
        tmp = Path(d)
        (tmp / "schedule").mkdir()
        for side in order:
            (tmp / side).mkdir()
            mode = ("record" if side == first else "replay") if trace else "train"
            calls.append(invoke(root, tmp, kind, side, commands(spec, trace), mode))
            log = (tmp / side / "train.out").read_text()
            if calls[-1]["rc"] != 0 or "NaNs=NO" not in log:
                failures.append(side + " training")
        if trace:
            for side in order:
                if (tmp / side / "native.ck").is_file():
                    calls.append(invoke(root, tmp, "shipping", side, evaluate(spec["seed"]), "eval"))
                    if calls[-1]["rc"] != 0:
                        failures.append(side + " evaluation")
        save(tmp / "run.json", dict(spec=spec, calls=calls, failures=failures))
        with ZipFile(output / (spec["label"] + ".zip"), "x", compression=ZIP_DEFLATED) as z:
            for f in sorted(tmp.rglob("*")):
                if f.is_file():
                    z.write(f, str(f.relative_to(tmp)))
    return failures


def launch(root, kind, setup):
    dest = root / "evidence" / (kind + ("-setup" if setup else ""))
    trace = kind == "diagnostic"
    refs = {}
    for name in KINDS if trace else ["shipping"]:
        refs[name] = {}
        for side, pin in PINS.items():
            b = root / "build" / name / side
            desc = read(root / "evidence" / ("build-" + name) / (side + ".json"))
            require(
                pin == desc["pin"] and sha(b / "metalpuffer") == desc["binary"], "binary was replaced"
            )
            require(all(sha(b / f) == v for f, v in desc["sources"].items()), "snapshot changed")
            require(not (b / "default.metallib").exists(), "unexpected metallib")
            refs[name][side] = desc["binary"]
    if not setup:
        require(
            not read(root / "evidence" / (kind + "-setup") / "end.json")["failures"], "failed setup"
        )
    jobs = schedule(kind, setup)
    dest.mkdir(parents=True, exist_ok=False)
    sources = ["PLAN.md", "run.py"] + (["instrument.py", "replay.hpp"] if trace else [])
    conf = dict(
        jobs=jobs,
        kind=kind,
        setup=setup,
        timeout_s=LIMIT,
        pins=PINS,
        binaries=refs,
        files={s: sha(HERE / s) for s in sources},
        revision=git("rev-parse", "HEAD").decode().strip(),
        commands={game: flags(game) for game in ("A", "B")},
        environment={"MP_NO_PSO_CACHE": "1"},
    )
    for name, cmd in dict(
        os=["sw_vers"],
        power=["pmset", "-g", "batt"],
        thermal=["pmset", "-g", "therm"],
        cpu=["sysctl", "-n", "machdep.cpu.brand_string"],
        memory=["sysctl", "-n", "hw.memsize"],
        compiler=["clang++", "--version"],
    ).items():
        conf[name] = subprocess.check_output(cmd, text=True).strip()
    require("AC Power" in conf["power"], "require AC")
    save(dest / "plan.json", conf)
    errors = {}
    for j in jobs:
        result = pair(root, dest, kind, j)
        if result:
            errors[j["label"]] = result
        print(j["label"], result or "complete", flush=True)
    save(
        dest / "end.json",
        dict(
            count=len(jobs),
            failures=errors,
            thermal=subprocess.check_output(["pmset", "-g", "therm"], text=True),
        ),
    )
    require(not errors, str(errors))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["build", "setup", "run"])
    p.add_argument("kind", choices=KINDS)
    p.add_argument("work", type=Path)
    a = p.parse_args()
    if a.action == "build":
        make(a.work.resolve(), a.kind)
    else:
        launch(a.work.resolve(), a.kind, a.action == "setup")
