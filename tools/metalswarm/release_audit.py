"""Read-only verification of upstream three-path results, activation and sin/cos receipts.

Historical JSON and live checks use the same numerical predicates. An archive
has no live binary/command binding and cannot satisfy a campaign release gate.
"""

from __future__ import annotations

import gzip
import subprocess
import sys
from collections import Counter
from pathlib import Path

from .archive import STUDY, from_git
from .common import (
    CONTRACT,
    PIN,
    REPO,
    canonical,
    clean_env,
    digest,
    finite,
    git,
    read,
    require,
    sha,
    strict_loads,
)

MODES = {"plugin": ("fp16", False), "inline": ("fp16", True), "fp32": ("fp32", False)}
H2H = REPO / "bench/head_to_head"
COVER = {
    "paddle_hit",
    "brick_hit",
    "terminal",
    "reset_mid_frameskip",
    "max_score",
    "max_speed",
    "ball_lost",
    "board_refill",
    "paddle_shrink",
    "speed_up",
}


def pin(name):
    file = REPO / name
    require(
        file.read_bytes() == git(REPO, "show", f"{PIN}:{name}", binary=True),
        "different pinned input " + name,
    )
    return file


def protocol():
    file = pin("bench/head_to_head/configs/parity.json")
    tapes = pin("bench/head_to_head/manifests/tapes.json")
    pin("bench/head_to_head/parity.py")
    pin("bench/head_to_head/common.py")
    stock = pin(CONTRACT["task"])
    plan = read(file)
    cases = {k: plan[k] for k in ("free", "long", "lockstep")}
    cases.update({k: plan["edge"] for k in plan["edge"]["sets"]})
    entries = read(tapes)
    require(entries.keys() == cases.keys(), "tape set drift")
    for name, row in entries.items():
        source = "free" if name == "lockstep" else name
        raw = gzip.decompress((H2H / "configs/replay" / (source + ".gz")).read_bytes())
        require(row == dict(sha256=digest(raw), bytes=len(raw)), "tape digest or length changed")
    return dict(
        protocol=sha(file),
        tapes=sha(tapes),
        plugin=sha(stock),
        cases=cases,
        state=plan["float_state_absolute_max"],
        observation=plan["observation_absolute_max"],
    )


def path_check(name, result, plan):
    kind, inline = MODES[name]
    require(
        result["backend"] == "metal"
        and result["pass"] is True
        and result["obs"] == kind
        and result["jit_inliner"] is inline
        and all(result[k] == plan[k] for k in ("protocol", "tapes", "plugin")),
        "different parity mode or protocol",
    )
    runs = result["runs"]
    require(runs.keys() == plan["cases"].keys(), "incomplete parity challenge")
    counts = Counter()
    for key, row in runs.items():
        expected = plan["cases"][key]
        lanes = expected["envs"]
        n = lanes * expected["steps"]
        require(
            row["obs"] == kind
            and row["device"] == "Apple M4"
            and row["initial_states"] == lanes
            and row["transitions"] == n
            and row["native_episodes"] == row["episodes"]
            and row["reset_fail"]
            == row["lanes_violating"]
            == row["discrete_mismatch_steps"]
            == row["log_mismatch_batches"]
            == row["obs_violations"]
            == 0
            and row["ref_discrete"] == row["device_discrete"]
            and row["first_violation"] is None
            and row["first_discrete"] is None,
            "discrete gate failed on " + key,
        )
        counts.update(row["coverage"])
        for metric, fields, bound in (
            ("state", 8, plan["state"]),
            ("observations", 118, plan["observation"]),
        ):
            values = row[metric]
            require(
                values["n"] == (n + lanes) * fields
                and 0 <= values["different"] <= values["n"]
                and 0 <= finite(values["max_abs"], metric) <= bound
                and 0 <= finite(values["mean_abs"], metric) <= bound
                and finite(values["sum_abs"], metric) >= 0,
                "numerical parity failed on " + key,
            )
    require(
        all(counts[k] > 0 for k in COVER)
        and runs["two_bricks"]["coverage"]["brick_hit"] >= plan["cases"]["two_bricks"]["envs"],
        "missing required event coverage",
    )
    return dict(
        mode=kind,
        jit=inline,
        cases=len(runs),
        coverage=dict(counts),
        transitions=sum(r["transitions"] for r in runs.values()),
        state_differences=sum(r["state"]["different"] for r in runs.values()),
        max_state_error=max(r["state"]["max_abs"] for r in runs.values()),
        observation_values=sum(r["observations"]["n"] for r in runs.values()),
        observation_differences=sum(r["observations"]["different"] for r in runs.values()),
        max_observation_error=max(r["observations"]["max_abs"] for r in runs.values()),
        discrete_mismatches=sum(r["discrete_mismatch_steps"] for r in runs.values()),
        observation_violations=sum(r["obs_violations"] for r in runs.values()),
    )


def numerical(activation, math, plugin):
    require(
        activation["half_finite"] == 63488
        and activation["nan_inputs"] == 2048
        and activation["new_nonfinite"] == activation["nan_masked"] == activation["inner_changes"] == 0
        and 0 <= finite(activation["max_abs_error"], "activation") <= 1e-6,
        "MinGRU activation mismatch",
    )
    require(
        math["plugin"] == plugin and [r["sign"] for r in math["checks"]] == [1, -1], "signed math mismatch"
    )
    source = (REPO / CONTRACT["task"]).read_text()
    for row in math["checks"]:
        require(
            row["inputs"] == 14 << 23
            and row["start_bits"] == 956301312
            and row["end_bits_exclusive"] == 1073741824,
            "math coverage",
        )
        for func in ("sin", "cos"):
            histogram = row[func + "_ulp_corrections"]
            bits = row["launch_" + func + "_bits"]
            require(
                histogram["0"] == row["inputs"]
                and not any(v for k, v in histogram.items() if k != "0")
                and f"as_type<float>({bits}u) * speed_tick" in source,
                "rounding or launch constant",
            )
    return dict(
        activation=activation,
        signed_arguments=sum(r["inputs"] for r in math["checks"]),
        checks=["sinf", "cosf"],
        nonzero_corrections=0,
    )


def validate(results, activation, math):
    plan = protocol()
    require(results.keys() == MODES.keys(), "missing parity path")
    paths = {name: path_check(name, item, plan) for name, item in results.items()}
    for key in ("reference", "binary"):
        require(len({report[key] for report in results.values()}) == 1, "inconsistent comparison binaries")
    # Run only the repository's original offline verdict reader, in isolation.
    # No action generation, metal dispatch, launcher or scorer is called.
    validator = """import json,sys,parity
records=json.load(sys.stdin)
if not all(parity.validate(r) for r in records.values()):
    raise SystemExit("upstream parity verdict disagrees")
"""
    subprocess.run(
        [sys.executable, "-B", "-c", validator],
        cwd=H2H,
        env=clean_env(),
        text=True,
        input=canonical(results),
        check=True,
        timeout=30,
    )
    return dict(
        paths=paths,
        numerics=numerical(activation, math, plan["plugin"]),
        upstream_reader=True,
        binary=results["plugin"]["binary"],
        reference=results["plugin"]["reference"],
        inputs={k: plan[k] for k in ("protocol", "tapes", "plugin", "state", "observation")},
    )


def historical():
    inputs = {}
    item = {}
    for name in MODES:
        raw = from_git(f"raw/release_parity/{name}.json")
        original = from_git(f"raw/parity/{name}.json")
        require(original == raw, "archived parity copies diverge")
        inputs[name] = digest(raw)
        item[name] = strict_loads(raw)
    math = from_git("raw/engine/math.json")
    activation = from_git("raw/engine/activation.json")
    inputs.update(math=digest(math), activation=digest(activation))
    return validate(item, strict_loads(activation), strict_loads(math)) | dict(
        kind="Reanalysis of archived release records only",
        eligible=False,
        live_metal_runs=0,
        pinned=PIN,
        study=STUDY,
        files=inputs,
        duplicate_parity_copies_excluded=3,
    )


def live(folder, tree):
    """Verify evidence from the release just built, in addition to the upstream exit codes."""
    from .validate import audit_games, policy, reconcile, training

    folder = Path(folder)
    base = folder / "baseline"
    paths = {name: read(base / "parity" / (name + ".json")) for name in MODES}
    stats = validate(paths, read(base / "activation.json"), read(base / "math.json"))
    require(
        stats["binary"] == sha(tree / "bench/learning/build/gate/audit_metal")
        and stats["reference"] == sha(tree / "bench/cross-platform/build/breakout_ref_fma.o"),
        "release parity executable drift",
    )
    games = base / "reference.csv.gz"
    ref = read(base / "reference.json")
    require(
        ref["original_identical"] is True
        and ref["episodes"] == 1024
        and ref["seed"] == 7000042
        and ref["hidden"] == 32
        and ref["layers"] == 1
        and ref["episode_sha256"] == sha(games),
        "release reference changed",
    )
    weights = []
    for trial in (base / "short", folder / "replay"):
        result = read(trial / "result.json")
        actual = audit_games(trial / "episodes.csv.gz", games)
        reconcile(actual, result)
        reconcile(actual, ref)
        metrics = training(trial / "train.jsonl")
        weights.append(policy(trial / "net.mpw"))
        require(
            result["training_seed"] == 42
            and result["seed"] == 7000042
            and result["mpw_sha256"] == weights[-1]
            and result["episode_sha256"] == sha(trial / "episodes.csv.gz")
            and result["steps"] == metrics["steps"]
            and result["engine_s"] * 1000 == metrics["engine_ms"],
            "seed 42 evidence drift",
        )
    require(weights[0] == weights[1], "seed 42 policy drift")
    return stats | dict(policy=weights[0], ordered_games=actual["games"], points=actual["score"])
