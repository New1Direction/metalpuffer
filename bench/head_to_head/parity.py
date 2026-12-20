"""Generate the portable challenge inputs and run an exhaustive, fail-closed comparison."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess

from common import (BUILD, CONFIG, HERE, MANIFESTS, RAW, ROOT, STOCK, XP, dump, read,
                    require, sha, source_check)

PLAN = CONFIG / "parity.json"
TAPES = HERE / "configs/replay"
INPUTS = MANIFESTS / "tapes.json"


def cases(plan):
    for name in ("free", "long", "lockstep"):
        yield name, plan[name], -1
    for i, name in enumerate(plan["edge"]["sets"]):
        yield name, plan["edge"], i


def tape_path(name):
    return TAPES / (("free" if name == "lockstep" else name) + ".gz")


def generate():
    plan = read(PLAN)
    TAPES.mkdir(exist_ok=True)
    manifest = {}
    for name, spec, kind in cases(plan):
        if name == "lockstep":
            manifest[name] = manifest["free"]
            continue
        args = [spec["envs"], spec["steps"], kind, plan["action_seed"],
                2 if name == "long" else 3]
        tape = subprocess.check_output([BUILD / "tape", *map(str, args)], cwd=ROOT)
        digest = hashlib.sha256(tape).hexdigest()
        manifest[name] = {"bytes": len(tape), "sha256": digest}
        output = tape_path(name)
        if output.exists():
            require(gzip.decompress(output.read_bytes()) == tape, f"generated tape differs: {name}")
        else:
            output.write_bytes(gzip.compress(tape, compresslevel=6, mtime=0))
    if INPUTS.exists():
        require(manifest == read(INPUTS), "input manifest changed")
    else:
        dump(INPUTS, manifest)


def accepted(row, spec, plan):
    count = spec["envs"] * spec["steps"]
    compared = count + spec["envs"]
    return (row["transitions"] == count and row["initial_states"] == spec["envs"]
            and row["reset_fail"] == row["lanes_violating"] == row["discrete_mismatch_steps"] == 0
            and row["episodes"] == row["native_episodes"] and row["log_mismatch_batches"] == 0
            and row["state"]["n"] == compared * 8 and row["observations"]["n"] == compared * 118
            and row["state"]["max_abs"] <= plan["float_state_absolute_max"]
            and row["observations"]["max_abs"] <= plan["observation_absolute_max"]
            and row["obs_violations"] == 0 and row["ref_discrete"] == row["device_discrete"]
            and row["first_violation"] is None and row["first_discrete"] is None)


def validate(result):
    plan = read(PLAN)
    require(result["protocol"] == sha(PLAN) and result["tapes"] == sha(INPUTS), "changed gate/inputs")
    rows = result["runs"]
    require(set(rows) == {name for name, _, _ in cases(plan)}, "incomplete replay")
    eligible = all(accepted(rows[name], spec, plan) for name, spec, _ in cases(plan))
    for event in ("paddle_hit", "brick_hit", "terminal", "reset_mid_frameskip", "max_score",
                  "max_speed", "ball_lost", "board_refill", "paddle_shrink", "speed_up"):
        require(sum(r["coverage"][event] for r in rows.values()) > 0, "uncovered event: " + event)
    require(rows["two_bricks"]["coverage"]["brick_hit"] >= plan["edge"]["envs"], "missing ties")
    return eligible


def replay(backend, plugin, output, obs):
    source_check(backend)
    plan = read(PLAN)
    binary = BUILD / ("audit_" + backend)
    if backend == "metal" and plugin != STOCK:
        require(plugin == BUILD / "reference_breakout.metal", "unknown plugin")
        binary = BUILD / "audit_reference"
        os.environ["H2H_LIBM"] = str(BUILD / "libm.bin")
    inputs = read(INPUTS)
    result = {"protocol": sha(PLAN), "tapes": sha(INPUTS), "backend": backend,
              "binary": sha(binary), "reference": sha(XP / "build/breakout_ref_fma.o"),
              "plugin": sha(plugin) if backend == "metal" else None, "obs": obs, "runs": {}}
    result["jit_inliner"] = bool(os.environ.get("H2H_CHECK_INLINE"))
    require(not output.exists(), f"will not overwrite {output}")
    for name, spec, kind in cases(plan):
        data = gzip.decompress(tape_path(name).read_bytes())
        require(hashlib.sha256(data).hexdigest() == inputs[name]["sha256"], "bad tape: " + name)
        args = [binary, "--envs", str(spec["envs"]), "--steps", str(spec["steps"]),
                "--mode", "edge" if kind >= 0 else "lockstep" if name == "lockstep" else "free"]
        if backend == "metal":
            args.extend(["--plugin", plugin, "--obs", obs])
        row = json.loads(subprocess.check_output(args, cwd=ROOT, input=data))
        result["runs"][name] = row
        dump(output.with_suffix(".partial"), result)
        print(name, row["transitions"], "discrete", row["discrete_mismatch_steps"], "max state",
              row["state"]["max_abs"], "obs fails", row["obs_violations"], "first", row["first_violation"])
    result["pass"] = validate(result)
    dump(output, result)
    output.with_suffix(".partial").unlink()
    print(backend, "local parity", "PASS" if result["pass"] else "FAIL")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=["metal", "cuda", "generate"])
    p.add_argument("--plugin", type=Path, default=STOCK)
    p.add_argument("--obs", choices=["fp16", "fp32"], default="fp16")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.backend == "generate":
        generate()
    else:
        target = args.out or RAW / args.backend / "parity.json"
        raise SystemExit(replay(args.backend, args.plugin.resolve(), target,
                                args.obs if args.backend == "metal" else "bf16"))
