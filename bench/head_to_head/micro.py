#!/usr/bin/env python3
"""Separate component probes after the sustained block. Never add overlapping rates."""

from __future__ import annotations
import argparse
import copy
import gzip
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import zipfile

from common import BUILD, CONFIG, ROOT, XP, dump, read, require, sha
from design import P, cmd, mode
from evidence import archive_names
from machine import environment_gate
from overlay import PLUGIN
from train import clean

ROLLOUTS = 104
SKIP = 8


def runtime(backend):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("H2H_", "MP_"))}
    if backend == "metal":
        env.update(H2H_LIBM=str(BUILD / "libm.bin"), MP_NO_PSO_CACHE="1")
    else:
        env.update(CUDA_CACHE_DISABLE="1")
    return env


def environment(backend, precision):
    args = (
        [BUILD / "port", "--plugin", PLUGIN, "--obs", precision]
        if backend == "metal"
        else [XP / "build/breakout_parity_cuda_fma"]
    )
    args.extend(
        [
            "--mode",
            "speed",
            "--steps",
            "4096",
            "--envs",
            "4096",
            "--repeats",
            "5",
            "--policy",
            "random",
            "--seed",
            "240003",
        ]
    )
    result = json.loads(
        subprocess.check_output(args, cwd=ROOT, env=runtime(backend), timeout=480)
    )
    require(result["result"]["replay_identical"], "speed block replay mismatch")
    return {
        "command": [str(x).replace(str(ROOT), "$REPO") for x in args],
        "binary": sha(args[0]),
        "data": result,
    }


def inference(j, base, work):
    m = mode(j)
    config = j["config"]
    record = read(base / "run.json")
    require(record["complete"], "first seed failed, no substitute inference weights")
    name = (
        "native.ck"
        if j["backend"] == "metal"
        else archive_names(record["checkpoints"][-1])[0]
    )
    file = work / name
    with zipfile.ZipFile(base / "evidence.zip") as z:
        file.write_bytes(z.read(name))
    require(
        sha(file) == record["checkpoints"][-1]["native_sha256"], "unexpected checkpoint"
    )
    inputs = work / "input"
    inputs.write_bytes(gzip.decompress((CONFIG / "inference.gz").read_bytes()))
    if j["backend"] == "metal":
        args = [
            BUILD / "trace_speed",
            inputs,
            "speed",
            str(config["layers"]),
            config["precision"],
            file,
        ]
        cwd = BUILD / m
    else:
        args = [
            BUILD / "cuda" / ("trace_" + m),
            inputs,
            "speed",
            str(config["layers"]),
            file,
        ]
        cwd = BUILD / "cuda"
    run = subprocess.run(
        args,
        env=runtime(j["backend"]),
        text=True,
        capture_output=True,
        timeout=180,
        cwd=cwd,
    )
    require(run.returncode == 0, run.stderr[-700:])
    times = [float(x) for x in run.stdout.splitlines() if re.fullmatch(r"\d+\.\d+", x)]
    require(len(times) == 6 and min(times) > 0, "missing inference times")
    return {
        "id": j["id"],
        "checkpoint": sha(file),
        "inputs": sha(inputs),
        "command": [clean(str(x), work) for x in args],
        "batch": 4096,
        "repeats": 128,
        "warm": 1,
        "seconds": times,
        "median_per_s": 4096 * 128 / statistics.median(times[1:]),
    }


def optimization(job, work):
    j = copy.deepcopy(job)
    j.update(
        seed=P["development"][-1],
        steps=ROLLOUTS * P["batch"],
        id="component-" + j["arm"],
    )
    args, cwd = cmd(j, work)
    args[0] = str(
        cwd / ("profile" if j["backend"] == "metal" else "profile_" + mode(j))
    )
    env = runtime(j["backend"])
    env["H2H_BOUNDARIES"] = str(ROLLOUTS)
    run = subprocess.run(
        args, env=env, cwd=cwd, text=True, capture_output=True, timeout=300
    )
    require(run.returncode == 0, clean((run.stdout + run.stderr)[-1400:], work))
    rows = []
    rewards = {}
    for line in run.stdout.splitlines():
        if line.startswith("device_split "):
            _, i, r, g, u, mega = line.split()
            rows.append(
                dict(
                    iteration=int(i),
                    rollout_ms=float(r),
                    gae_ms=float(g),
                    train_ms=float(u),
                    jit=int(mega),
                )
            )
        if line.startswith("reward_sample "):
            n, total, clamped, *counts = map(int, line.split()[1:])
            require(
                n == sum(counts) == P["batch"]
                and total == sum(i * v for i, v in enumerate(counts))
                and clamped == sum(counts[1:]),
                "reward histogram",
            )
            rewards = dict(
                decisions=n,
                raw_sum=total,
                clipped_sum=clamped,
                histogram={str(i): x for i, x in enumerate(counts) if x},
            )
    require([r["iteration"] for r in rows] == list(range(ROLLOUTS)), "missing profile")
    c = j["config"]
    updates = int(c["replay_ratio"] * P["batch"] / c["minibatch"])
    times = [r["train_ms"] / 1000 for r in rows[SKIP:]]
    require(min(times) > 0, "invalid timing")
    return {
        "development_seed": j["seed"],
        "command": [clean(x, work) for x in args],
        "binary": sha(args[0]),
        "gpu_ms": rows,
        "excluded": SKIP,
        "updates_per_rollout": updates,
        "minibatch": c["minibatch"],
        "seconds": sum(times),
        "samples_per_s": updates * c["minibatch"] / statistics.mean(times),
        "optimizer_updates_per_s": updates / statistics.mean(times),
        "effective_steps_per_s": P["batch"] / statistics.mean(times),
        "last_training_batch": rewards,
    }


def run(backend, folder, out):
    gate = environment_gate(backend, folder)
    out.mkdir(exist_ok=False, parents=True)
    data = {
        "backend": backend,
        "gate": gate,
        "environment": {},
        "optimization": {},
        "inference": {},
    }
    for precision in ("fp16", "fp32") if backend == "metal" else ("bf16",):
        env = environment(backend, precision)
        data["environment"][precision] = env
        print(
            "Env",
            precision,
            env["data"]["result"]["median_transitions_per_s"],
            flush=True,
        )
        dump(out / "components.partial", data)
    jobs = read(folder / "confirm/plan.json")["jobs"]
    for key in "ABH":
        j = next(x for x in jobs if x["arm"] == key and x["seed"] == P["confirm_start"])
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            data["inference"][key] = inference(j, folder / "confirm" / j["id"], work)
            data["optimization"][key] = optimization(j, work)
            print(
                key,
                data["inference"][key]["median_per_s"],
                data["optimization"][key]["samples_per_s"],
            )
            dump(out / "components.partial", data)
    dump(out / "components.json", data)
    (out / "components.partial").unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=("metal", "cuda"))
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.backend, args.folder.resolve(), args.out.resolve())
