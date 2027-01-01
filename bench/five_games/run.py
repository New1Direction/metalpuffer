#!/usr/bin/env python3
"""Run the registered five-game protocol. See PLAN.md for commands and seeds."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import cuda
import protocol
import records
from protocol import EXT, GAMES, HERE, PLAN, ROOT, git, seeds, settings, sha
from records import TARGETS, save


def sources():
    # The targets commit changes HEAD between phases. The evaluator, settings
    # and training sources must remain the same.
    files = [*(p for p in HERE.glob("*.py") if not p.name.startswith("test_")),
             *HERE.glob("*.c"), *HERE.glob("*.h"),
             *HERE.glob("headless/*.h"), HERE / "PLAN.md", ROOT / "runtime/puffernet.h",
             ROOT / "Makefile", HERE.parent / "cross-platform/runner/doctor.py"]
    for tree in ("src", "shaders", "envs"):
        files.extend(ROOT / p for p in git(ROOT, "ls-files", tree).splitlines())
    data = "".join(f"{p.relative_to(ROOT)} {sha(p)}\n" for p in sorted(files))
    return hashlib.sha256(data.encode()).hexdigest()


def metal_command(plugin, game, arm, seed, folder):
    flags = PLAN["metal"]["main" if arm == "untrained" else arm]
    batch = int(flags[flags.index("--num-envs") + 1]) * int(flags[flags.index("--bptt") + 1])
    budget = PLAN["games"][game]["steps"]
    steps = 0 if arm == "untrained" else budget // batch * batch
    command = [str(ROOT / "metalpuffer"), "--env-lib", str(plugin), *flags,
               "--total-steps", str(steps), "--seed", str(seed), "--no-tui",
               "--log", str(folder / "train.jsonl"), "--export-infer", str(folder / "net.mpw")]
    return command, batch, steps


def validate_metal(folder, batch, steps):
    count = 0
    with (folder / "train.jsonl").open() as log:
        for count, line in enumerate(log, 1):
            row = json.loads(line)
            if (row["iter"] != count or row["steps"] != count * batch
                    or not all(math.isfinite(row[key]) for key in ("pg_loss", "vf_loss", "grad_norm"))):
                raise ValueError(f"invalid training record {count}")
    if count * batch != steps or not (folder / "net.mpw").is_file():
        raise ValueError("incomplete Metal training or missing export")
    return folder / "net.mpw"


def shape(source, game, arm):
    if arm in ("stock", "tuned"):
        policy = settings(source, game if arm == "tuned" else None)["policy"]
        return policy["hidden_size"], policy["num_layers"]
    flags = PLAN["metal"]["main" if arm == "untrained" else arm]
    return flags[flags.index("--hidden") + 1], flags[flags.index("--layers") + 1]


def evaluate(folder, binary, model, dims, row):
    args = [str(binary), str(PLAN["evaluation_seed"]), str(PLAN["episodes"]), str(PLAN["episode_limit"])]
    if model:
        args += ["stock" if row["arm"] in ("stock", "tuned") else "mpw", str(model), *dims]
        row["policy_sha256"] = sha(model)
    episodes = folder / "episodes.csv"
    with episodes.open("w") as out, (folder / "score.log").open("w") as log:
        subprocess.run(args, stdout=out, stderr=log, check=True, timeout=86400)
    row.update(score=records.score_file(episodes, row["game"]), episodes_sha256=sha(episodes))


def train(command, cwd, folder, row):
    row["command"] = command
    clean = {k: v for k, v in os.environ.items() if not k.startswith("MP_")}
    with (folder / "train.log").open("w") as log:
        subprocess.run(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, env=clean,
                       check=True, timeout=14400)


def stock_policy(stock, game, arm, seed):
    path = stock / game / arm / str(seed)
    result = records.record(path, game, arm, seed)
    if not result["ok"]:
        return None
    model = path / result["policy"]
    if not model.resolve().is_relative_to(path.resolve()) or sha(model) != result["policy_sha256"]:
        raise ValueError(f"{path}: missing or changed stock checkpoint")
    return model


def previous(options, folder, game, arm, seed):
    # An interrupted policy already consumed its seed. Keep its log and any
    # partial files. Only random play is a repeatable, untrained diagnostic.
    if not (folder / "result.json").exists():
        if arm == "random":
            return None
        save(folder / "result.json", dict(game=game, arm=arm, seed=seed, ok=False,
                                         error="interrupted before completion"))
    if options.stage == "stock":
        stock_policy(options.out, game, arm, seed)
    else:
        records.score(folder, game, arm, seed)
    return records.record(folder, game, arm, seed)


def attempt(options, source, game, arm, seed):
    folder = options.out / game / arm
    if arm != "random":
        folder /= str(seed)
    build = options.out / "build" / game
    if options.resume and folder.exists():
        result = previous(options, folder, game, arm, seed)
        if result is not None:
            return result
    else:
        folder.mkdir(parents=True)
    start = time.monotonic()
    row = dict(game=game, arm=arm, seed=seed, ok=False)
    try:
        args = source, game, seed, folder, PLAN["games"][game]["steps"], arm == "tuned"
        if options.stage == "stock":
            row["trainer"] = sha(source / "puffer")
            train(cuda.command(*args), source, folder, row)
            model = cuda.validate(*args)
            row.update(policy=str(model.relative_to(folder)), policy_sha256=sha(model),
                       steps=int(model.stem))
        else:
            model = None
            if arm in ("stock", "tuned"):
                model = stock_policy(options.stock, game, arm, seed)
                if model is None:
                    raise ValueError("upstream training failed")
            elif arm != "random":
                cmd, batch, steps = metal_command(build / ("plugin" + EXT), game, arm, seed, folder)
                train(cmd, ROOT, folder, row)
                model = validate_metal(folder, batch, steps)
                row.update(steps=steps)
            evaluate(folder, build / "score", model, shape(source, game, arm) if model else None, row)
        row["ok"] = True
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, csv.Error) as exc:
        row["error"] = str(exc)
    row["seconds"] = time.monotonic() - start
    save(folder / "result.json", row)
    if arm == "random" and row["ok"]:
        print(f'{game}: random mean {row["score"]:.6g} over {PLAN["episodes"]:,} episodes', flush=True)
    else:
        outcome = row.get("score", "saved") if row["ok"] else "FAILED " + row["error"]
        print(game, arm, seed, outcome, flush=True)
    return row


def display(targets, results):
    summary = records.report(targets, results)
    save(results / "report.json", summary)
    for game in GAMES:
        data = summary["games"][game]
        if data["target"] is None:
            print(game, "no verdict,", data["reason"])
        else:
            print(game, "target", data["target"], "main", data["arms"]["main"]["passed"],
                  "of 10, Breakout", data["arms"]["breakout"]["passed"], "of 10")
    print(f'{summary["learned"]} of 5 games learned with the main recipe')
    if not summary["passed"]:
        raise SystemExit("The main recipe did not meet the four-game rule.")


def metal_build(resume):
    library = ROOT / "default.metallib"
    if not resume:
        if library.exists() and subprocess.run(["xcrun", "-sdk", "macosx", "-f", "metal"],
                                               stdout=subprocess.DEVNULL).returncode:
            raise ValueError("cannot rebuild existing default.metallib without the Metal compiler")
        subprocess.run(["make", "-B", "-j4", "all"], cwd=ROOT, check=True)
    return dict(trainer=sha(ROOT / "metalpuffer"), metallib=sha(library) if library.exists() else None)


def prepare(options, source, meta):
    folder = options.out
    if options.stage in ("calibrate", "train"):
        meta["device"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                                 text=True).strip()
        meta.update(metal_build(options.resume))
    if options.stage == "stock":
        meta["device"] = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version",
                                                  "--format=csv,noheader"], text=True).strip()
        meta["nvcc"] = subprocess.check_output(["nvcc", "--version"], text=True).strip()
    if options.resume:
        prior = records.metadata(folder, options.stage)
        if prior["platform"] != platform.platform() or any(prior[k] != v for k, v in meta.items()):
            raise ValueError("cannot resume with changed sources, host, trainer or inputs")
        for game, info in prior["games"].items():
            build = folder / "build" / game
            if sha(build / ("plugin" + EXT)) != info["plugin"] or sha(build / "score") != info["scorer"]:
                raise ValueError(f"{game}: changed plugin or scorer")
    else:
        meta["started"] = datetime.now(timezone.utc).isoformat()
        meta.update(protocol.preflight(source, folder / "build"))
        if options.stage == "train":
            baseline = records.metadata(options.calibration, "calibrate")
            if any(meta[key] != baseline[key] for key in ("platform", "device", "compiler")):
                raise ValueError("use the same Mac and compiler as calibration")
        save(folder / "run.json", meta)


def run(options):
    protocol.check_recipe()
    stage = options.stage
    if stage == "report":
        return display(records.frozen(options.calibration), options.results)
    if stage == "stock" and (platform.system() != "Linux" or not shutil.which("nvcc")
                             or not shutil.which("nvidia-smi")):
        raise SystemExit("Stock training needs an NVIDIA CUDA host with nvcc and nvidia-smi.")
    if stage in ("calibrate", "train") and (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise SystemExit("This stage requires Apple silicon and Metal. Use 'check' for the portable run.")
    meta = dict(stage=stage, commit=git(ROOT, "rev-parse", "HEAD"), sources=sources())
    if stage == "train":
        targets = records.frozen(options.calibration)
        if targets["sources"] != meta["sources"]:
            raise ValueError("source changed after calibration")
        meta["targets"] = sha(TARGETS)
    if stage == "calibrate":
        if TARGETS.exists():
            raise SystemExit("Targets already exist. Never overwrite a registered calibration.")
        prior = records.metadata(options.stock, "stock")
        if prior["sources"] != meta["sources"]:
            raise ValueError("stock stage used different source files")
        digest = hashlib.sha256((options.stock / "run.json").read_bytes())
        for game in GAMES:
            for arm in ("stock", "tuned"):
                for seed in seeds(game, arm):
                    stock_policy(options.stock, game, arm, seed)
                    digest.update((options.stock / game / arm / str(seed) / "result.json").read_bytes())
        meta["stock_inputs"] = digest.hexdigest()
    source = protocol.checkout()
    folder = options.out
    if not options.resume:
        folder.mkdir(parents=True)
    print("Saving to", folder, flush=True)
    prepare(options, source, meta)
    failures = 0
    if stage == "stock":
        library_paths = cuda.linker_paths(folder / "build")
    for game in GAMES:
        if stage in ("check", "calibrate"):
            row = attempt(options, source, game, "random", PLAN["evaluation_seed"])
            if not row["ok"]:
                raise SystemExit(f"Random control failed for {game}. See {folder}.")
        if stage == "check":
            continue
        if stage == "stock":
            cuda.build(source, game, folder / game / "build.log", library_paths)
        arms = {"stock": ("stock", "tuned"), "calibrate": ("untrained", "stock", "tuned"),
                "train": ("main", "breakout")}[stage]
        for arm in arms:
            for seed in seeds(game, arm):
                row = attempt(options, source, game, arm, seed)
                failures += not row["ok"]
    if failures:
        print(f"{failures} failed seeds retained in {folder}", file=sys.stderr)
    if stage == "calibrate":
        data = records.calibration(folder)
        save(TARGETS, data)
        print("Review and commit", TARGETS, "before training.")
    elif stage == "train":
        display(targets, folder)
    elif stage == "check":
        print("Parity and random controls complete. No policies were trained.")
    elif failures:
        raise SystemExit("Stock block finished with failures. Keep all records for calibration.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(resume=False)
    stages = parser.add_subparsers(dest="stage", required=True)
    for stage, help_text in {
        "check": "compare plugins and run random play on the CPU",
        "stock": "train default and tuned PufferLib policies on NVIDIA",
        "calibrate": "score stock and initial policies on Apple silicon",
        "train": "train both MetalPuffer recipes against committed targets",
        "report": "rebuild the verdict from recorded episodes",
    }.items():
        cmd = stages.add_parser(stage, help=help_text)
        if stage in ("stock", "calibrate", "train"):
            cmd.add_argument("--resume", action="store_true",
                             help="continue the same run, counting interrupted seeds as failures")
        if stage != "report":
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            cmd.add_argument("--out", type=Path, required=stage != "check",
                             default=HERE / "runs" / stamp, help="new results directory")
        if stage == "calibrate":
            cmd.add_argument("--stock", type=Path, required=True)
        if stage in ("train", "report"):
            cmd.add_argument("--calibration", type=Path, required=True)
        if stage == "report":
            cmd.add_argument("--results", type=Path, required=True)
    options = parser.parse_args()
    if hasattr(options, "out"):
        options.out = options.out.resolve()
    try:
        # PufferLib builds one game at a time into the same executable.
        work = HERE / "work"
        work.mkdir(exist_ok=True)
        with (work / "runner.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(options)
    except (ValueError, OSError, subprocess.SubprocessError, KeyError) as exc:
        sys.exit(f"Five-game benchmark stopped: {exc}")


if __name__ == "__main__":
    main()
