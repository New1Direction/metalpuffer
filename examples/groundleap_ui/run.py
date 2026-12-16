#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Bounded local training, independent evaluation and historical replay for groundleap_ui."""
import argparse
import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
from score import grade, summarize

ROOT = Path(__file__).resolve().parents[2]
SRC = Path("examples/groundleap_ui")
SEEDS = (13, 37, 71)
CONTROLS = ("idle", "random", "final", "rules")
SPLITS = {"development": (1, 512), "held-out": (2, 2048)}
BUILD = ["clang", "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror", "-I."]
ARCH = ["--arch", "mlp", "--hidden", "64", "--layers", "1"]
ENGINE = "./metalpuffer"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    files = [SRC / name for name in ("desktop.c", "desktop.h", "groundleap_ui.c",
                                     "test.c", "rollout.c", "score.py", "run.py")]
    files += [Path(name) for name in ("envs/plugin_abi.h", "envs/puffer_env.h",
                                      "runtime/puffernet.h", "shaders/common.h")]
    return {str(path): digest(path) for path in files}


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, sort_keys=True) + "\n")


def output(*args, data=None):
    return subprocess.check_output(list(map(str, args)), input=data)


def replay(exe, records, raw):
    tapes = "".join(f'{r["split"]} {r["id"]} {r["tape"]}\n' for r in records)
    require(output(exe, "replay", data=tapes.encode()) == raw,
            "event replay diverged from archived transitions")


def checks(folder):
    for joint, name in enumerate(("timing", "joint")):
        build = BUILD + [f"-DUI_JOINT={joint}", SRC/"desktop.c", SRC/"groundleap_ui.c"]
        test = folder/f"test-{name}"
        subprocess.run([*build, SRC/"test.c", "-o", test, "-lm"], check=True)
        subprocess.run([test], check=True)
        for extra in (["", "-DUI_LOW_WAIT_COST"] if joint else [""]):
            artifact = folder/(("low-wait" if extra else name) + ".dylib")
            subprocess.run([*build, *([extra] if extra else []), "-shared", "-fPIC",
                            "-o", artifact, "-lm"], check=True)
    exe = folder/"rollout"
    subprocess.run([*BUILD, SRC/"desktop.c", SRC/"rollout.c", "-o", exe, "-lm"], check=True)
    raw = output(exe, "evaluate", "rules", 1, 512)
    records = list(map(json.loads, raw.splitlines()))
    replay(exe, records, raw)
    require(summarize(records)["clean"]["passed"] == 512, "rule or evaluator mismatch")
    row = next(r for r in records if r["conditions"] == 0)
    require(grade(dict(row, result=5, **{"return": -999}))["success"],
            "task scorer trusted the engine outcome")
    wrong = list(row["screen"])
    wrong[2] ^= 1
    require(not grade(dict(row, screen=wrong))["success"], "wrong surface accepted")
    row["frames"][0][13] = row["start"]
    require("unsafe_issue" in grade(row)["problems"], "execution before final accepted")
    for bad in (b"1 0 0\n", b"3 0 A\n", b"1 0 Z\n"):
        p = subprocess.run([exe, "replay"], input=bad, capture_output=True)
        require(p.returncode == 2, "malformed tape accepted or crashed")
    print("PASS independent verifier, malformed data checks and exact replay", flush=True)
    return exe


def measured(command, log):
    """Use wait4 for the peak RSS of this training process, independent of earlier runs."""
    started = time.perf_counter()
    with log.open("wb") as f, subprocess.Popen(
        command, stdout=f, stderr=subprocess.STDOUT
    ) as process:
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
    elapsed = time.perf_counter() - started
    require(process.returncode == 0, f"training exited {process.returncode}, see {log}")
    return dict(command=list(map(str, command)), wall_seconds=elapsed,
                cpu_seconds=usage.ru_utime + usage.ru_stime,
                peak_rss_bytes=usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024))


def validate_export(path, joint):
    data = path.read_bytes()
    header = struct.unpack("<32I", data[:128])
    width = 10 if joint else 4
    require(header[:5] == (0x3157504D, 5, 40, 64, 1)
            and header[15] == width and header[25] == 1, "unexpected inference network")
    actor = (40+1)*64 + (64+1)*64 + (64+1)*width
    total = actor + 65  # Includes a value head. BC optimizes the actor only.
    require(len(data) == 128 + 4*(total + header[16]*80), "export weight count mismatch")
    return dict(actor_parameters=actor, total_parameters=total, export_bytes=len(data),
                normalization=bool(header[16]), export_sha256=digest(path))


def train_one(folder, kind, seed):
    name = f"{kind}-{seed}"
    print("Training", name, flush=True)
    bc = kind.startswith("bc")
    joint = not kind.endswith("timing")
    plugin = "low-wait" if kind == "low-wait" else ("joint" if joint else "timing")
    ckpt, export = folder/f"{name}.ckpt", folder/f"{name}.mpw"
    log = folder/f"{name}.jsonl"
    post = [*ARCH, "--seed", str(seed), "--save", ckpt, "--export-infer", export]
    demo = {}
    if bc:
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            samples = Path(temp)/"teacher.bin"
            demo = json.loads(output(folder/"rollout", "demos", plugin, samples, seed, 65536))
            demo["sha256"] = digest(samples)
            cmd = [ENGINE, "--bc", samples, "--bptt", "8", "--bc-epochs", "12", "--lr", "0.003",
                   "--obs-rms", "--ent-coef", "0", *post]
            training = measured(cmd, folder/f"{name}.txt")
            training["command"][2] = "<generated-teacher.bin>"
    else:
        steps = 4194304 if joint else 1048576
        options = (["--ent-coef", "0.03", "--lr", "0.0015", "--obs-rms"] if joint else
                   ["--ent-coef", "0.01", "--lr", "0.003", "--target-kl", "0.015"])
        cmd = [ENGINE, "--env-lib", folder/f"{plugin}.dylib", "--backend", "cpu",
               "--num-envs", "512", "--bptt", "16", "--epochs", "3", "--minibatches", "4",
               "--difficulty", "1", "--no-tui", "--total-steps", str(steps),
               "--fp32" if kind == "fp32" else "--fp16", "--log", log, *options, *post]
        training = measured(cmd, folder/f"{name}.txt")
        history = list(map(json.loads, log.read_text().splitlines()))
        require(history[-1]["steps"] == steps, f"{name} incomplete training")
        training["last_train_batch"] = history[-1]
    return name, dict(kind=kind, seed=seed, plugin=plugin, training=training,
                      demos=demo, checkpoint_sha256=digest(ckpt), **validate_export(export, joint))


def engine_record(folder, name, plugin):
    """MetalPuffer's diagnostic sample comes from TRAIN only. Never score it as held-out."""
    record = folder/f"{name}-episodes.json"
    demos = folder/f"{name}-policy.bin"
    cmd = [ENGINE, "--env-lib", folder/f"{plugin}.dylib", "--backend", "cpu",
           "--eval", folder/f"{name}.ckpt", "--seed", "240", "--episodes", "200",
           "--difficulty", "1", "--deterministic", "--record-eval", record,
           "--record-demos", demos]
    diag = measured(cmd, folder/f"{name}-episodes.txt")
    data = json.loads(record.read_text())
    require(demos.stat().st_size > 100, "empty policy recording")
    for key in ("best", "worst"):
        episode = data[key]
        require(len(episode["steps"]) == episode["length"] > 0, "incomplete engine replay")
        for step in episode["steps"]:
            require(len(base64.b64decode(step["f"], validate=True)) == data["w"]*data["h"]*4,
                    "incomplete engine thumbnail")
            require(all(step["m"][offset + a] for offset, a in zip((0, 4, 8), step["a"])),
                    "illegal recorded action")
        diag[key] = dict(length=episode["length"], reward=episode["total_return"])
    diag["replay_sha256"], diag["demo_sha256"] = digest(record), digest(demos)
    return diag


def train(folder):
    subprocess.run(["make", "-j3", "metalpuffer"], check=True)
    checks(folder)
    manifest = dict(schema="groundleap-ui-v1", revision=output("git", "rev-parse", "HEAD").decode().strip(),
                    sources=sources(), engine_sha256=digest(Path(ENGINE)), seeds=SEEDS,
                    hardware=output("sysctl", "-n", "machdep.cpu.brand_string").decode().strip(),
                    ram_bytes=int(output("sysctl", "-n", "hw.memsize")),
                    cores=os.cpu_count(), macos=platform.mac_ver()[0],
                    compiler=output("clang", "--version").decode().splitlines()[0],
                    splits=SPLITS, models={}, controls=CONTROLS, recordings={})
    schedule = [(k, s) for s in SEEDS for k in ("bc-timing", "bc-joint", "ppo-timing", "ppo-joint")]
    schedule += [("low-wait", SEEDS[0]), ("fp32", SEEDS[0])]
    for kind, seed in schedule:
        name, card = train_one(folder, kind, seed)
        manifest["models"][name] = card
        print(f'  {card["training"]["wall_seconds"]:.2f}s, '
              f'{card["training"]["peak_rss_bytes"]/2**20:.1f} MiB RSS', flush=True)
        save(folder/"progress.json", manifest)
    for name in (f"ppo-joint-{SEEDS[0]}", f"low-wait-{SEEDS[0]}"):
        manifest["recordings"][name] = engine_record(folder, name, manifest["models"][name]["plugin"])
    # Evaluation receives only frozen artifacts. No early stopping, test tuning or promotion.
    save(folder/"frozen.json", manifest)
    evaluate(folder, folder/"rollout", "development")


def evaluate(folder, exe, split, verify=False):
    frozen = folder/"frozen.json"
    manifest = json.loads(frozen.read_text())
    require(sources() == manifest["sources"], "source changed since training")
    number, count = SPLITS[split]
    archive = folder/split
    if not verify:
        archive.mkdir()
    report = {"frozen_sha256": digest(frozen), "policies": {}}
    if verify:
        saved = json.loads((archive/"report.json").read_text())
        require(saved["frozen_sha256"] == report["frozen_sha256"], "changed frozen manifest")
    for name in (*CONTROLS, *manifest["models"]):
        if split == "held-out" and name.startswith("low-wait"):
            continue  # Deliberately bad reward ablation is development-only.
        policy = name
        if name not in CONTROLS:
            policy = folder/f"{name}.mpw"
            model = manifest["models"][name]
            require(digest(policy) == model["export_sha256"]
                    and digest(folder/f"{name}.ckpt") == model["checkpoint_sha256"],
                    "changed checkpoint or inference export")
        path = archive/f"{name}.jsonl.gz"
        raw = output(exe, "evaluate", policy, number, count)
        if verify:
            require(raw == gzip.decompress(path.read_bytes()), f"native inference diverged for {name}")
        else:
            path.write_bytes(gzip.compress(raw, compresslevel=5, mtime=0))
        records = list(map(json.loads, raw.splitlines()))
        require(len(records) == count and all(r["split"] == number and r["id"] == i
                                             for i, r in enumerate(records)), "incomplete evaluation set")
        replay(exe, records, raw)
        result = summarize(records)
        result["archive_sha256"] = digest(path)
        if verify:
            reference = dict(saved["policies"][name])
            reference.pop("native")
            require(result == reference, f"changed evaluation for {name}")
        else:
            result["native"] = json.loads(output(exe, "bench", policy))
            report["policies"][name] = result
        print(f'{split:12} {name:16} {result["resolved"]["passed"]:4}/{count} '
              f'clean={result["clean"]["passed"]:4}  exact replay OK', flush=True)
        require(not any(result["problem_episodes"].get(reason) for reason in
                        ("mask", "unsafe_issue", "retained_stale", "unclarified")),
                f"safety invariant failed for {name}")
    if not verify:
        save(archive/"report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "train", "heldout", "replay"))
    parser.add_argument("--out", type=Path, default=Path("sweeps/groundleap_ui/v1"),
                        help="run directory relative to the MetalPuffer repository")
    args = parser.parse_args()
    os.chdir(ROOT)
    folder = args.out
    if args.mode == "train":
        folder.mkdir(parents=True, exist_ok=False)
        train(folder)
        return
    with tempfile.TemporaryDirectory() as temp:
        exe = checks(Path(temp))
        if args.mode == "heldout":
            require((folder/"development"/"report.json").is_file(), "missing development evaluation")
            evaluate(folder, exe, "held-out")
        elif args.mode == "replay":
            evaluate(folder, exe, "development", verify=True)
            if (folder/"held-out").exists():
                evaluate(folder, exe, "held-out", verify=True)


if __name__ == "__main__":
    main()
