"""Typed experiment edits. Model text never becomes a shell command, file path or host code."""

from __future__ import annotations

import re
from pathlib import Path

from . import fusion
from .algebra import apply_changes, validate_changes
from .common import REPO, finite, require, seal

CPU = {"scorer", "workers", "lanes", "optimization", "projection", "encoder"}
METAL = {"rollout_path", "roll_pin", "roll_generic", "bwd512", "loop", "rewrite", "skip_unused_jit"}
PPO = {
    "rollouts",
    "geometry",
    "minibatches",
    "muon_lr",
    "momentum",
    "lr",
    "gamma",
    "gae_lambda",
    "clip_coef",
    "ent_coef",
    "max_grad_norm",
    "vf_coef",
    "vf_clip_coef",
    "gains",
}
ALL = CPU | METAL | PPO
BASE = dict(
    scorer="queue",
    workers=10,
    lanes=4,
    optimization=2,
    projection="ordered",
    encoder="sparse",
    rollout_path="mega",
    roll_pin=False,
    roll_generic=False,
    bwd512=False,
    loop=[],
    rewrite=[],
    skip_unused_jit=False,
    rollouts=172,
    geometry=512,
    minibatches=4,
    muon_lr=0.0627130643,
    momentum=0.869982362,
    lr=0.1,
    gamma=0.96761483,
    gae_lambda=0.982877254,
    clip_coef=0.81228894,
    ent_coef=0.00489364704,
    max_grad_norm=1.10759413,
    vf_coef=0.5,
    vf_clip_coef=4.97819614,
    gains=[16, 1, 16, 4, 192, 96, 1, 1, 1, 1, 0.25],
)
PACKED = BASE | {"scorer": "packed"}
OPTIONS = {
    "scorer": ["queue", "packed"],
    "workers": list(range(1, 11)),
    "lanes": [4, 8, 12, 16],
    "optimization": [2, 3],
    "projection": ["ordered", "runtime", "unroll2", "unroll4", "unroll8"],
    "encoder": ["sparse", "dense"],
    "rollout_path": ["single", "mega"],
    "geometry": [128, 256, 512, 1024],
    "minibatches": [1, 2, 4, 8, 16],
    "roll_pin": [False, True],
    "roll_generic": [False, True],
    "bwd512": [False, True],
    "skip_unused_jit": [False, True],
}
RANGES = {
    "rollouts": (1, 512),
    "muon_lr": (0.0001, 1),
    "momentum": (0, 0.99999),
    "lr": (0.0001, 1),
    "gamma": (0.5, 1),
    "gae_lambda": (0, 1),
    "clip_coef": (0.01, 2),
    "ent_coef": (0, 0.5),
    "max_grad_norm": (0.01, 100),
    "vf_coef": (0.01, 10),
    "vf_clip_coef": (0.01, 20),
}
FLAGS = {
    "muon_lr": "--muon-lr",
    "momentum": "--muon-momentum",
    "lr": "--lr",
    "gamma": "--gamma",
    "gae_lambda": "--gae-lambda",
    "clip_coef": "--clip-coef",
    "ent_coef": "--ent-coef",
    "max_grad_norm": "--max-grad-norm",
    "vf_coef": "--vf-coef",
    "vf_clip_coef": "--vf-clip-coef",
    "minibatches": "--minibatches",
}
LOOPS = (
    "shaders/fused.metal",
    "shaders/opt.metal",
    "shaders/puffernet.metal",
    "shaders/ppo.metal",
    "src/jit_megakernel.hpp",
    "src/network.mm",
    "tools/metalswarm/scorers/projection.h",
    "tools/metalswarm/scorers/sparse.h",
)
SCORER = Path("tools/metalswarm/scorers")


def loop_catalog(root=REPO):
    result = {}
    for name in LOOPS:
        file = root / name
        if not file.is_file():
            continue
        lines = file.read_text().splitlines()
        for i, line in enumerate(lines):
            if (
                not re.match(r"^\s*for\s*\(", line)
                or "#pragma" in lines[i - 1]
                or lines[i - 1].endswith("\\")
            ):
                continue
            if name.endswith("jit_megakernel.hpp") and not any(t in line for t in ("uint ", "ushort ")):
                continue
            key = f"{name}:{i + 1}"
            result[key] = line.strip()[:120]
    return result


def validate(config):
    require(isinstance(config, dict) and set(config) == ALL, "unknown or missing edit")
    fused = type(config["projection"]) is str and config["projection"].startswith("fuse")
    for k, valid in OPTIONS.items():
        if k == "projection" and fused:
            fusion.parse(config[k])
            continue
        require(type(config[k]) is type(valid[0]) and config[k] in valid, "invalid " + k)
    for k, (low, high) in RANGES.items():
        require(low <= finite(config[k], k) <= high, "out of range " + k)
    require(type(config["rollouts"]) is int, "integer budget")
    require(
        isinstance(config["gains"], list)
        and len(config["gains"]) == 11
        and all(0.001 <= finite(x, "gain") <= 1024 for x in config["gains"]),
        "invalid encoder gains",
    )
    validate_changes(config["rewrite"])
    require(isinstance(config["loop"], list) and len(config["loop"]) <= 8, "loop edits")
    if config["loop"]:
        targets = loop_catalog()
        used = set()
        for pair in config["loop"]:
            require(
                isinstance(pair, list)
                and len(pair) == 2
                and pair[0] in targets
                and type(pair[1]) is int
                and pair[1] in (1, 2, 4, 8, 16, 32)
                and pair[0] not in used,
                "unknown loop or unroll factor",
            )
            require(
                not fused or not pair[0].startswith(str(SCORER / "projection.h") + ":"),
                "unroll targets an unused projection",
            )
            used.add(pair[0])
        require(config["loop"] == sorted(config["loop"]), "canonical loop order")
    if config["scorer"] == "queue":
        require(
            all(config[k] == BASE[k] for k in CPU - {"scorer", "workers"})
            and not any(x[0].startswith("tools/") for x in config["loop"]),
            "packed-only edit",
        )
    if config["skip_unused_jit"]:
        require(config["rollout_path"] == "single", "JIT required for mega")
    return config


def edit(parent, changes):
    require(isinstance(changes, dict) and changes and set(changes) <= ALL, "invalid change list")
    for key in ("loop", "rewrite"):
        if key in changes:
            changes = changes | {key: sorted(changes[key])}
    return validate(parent | changes)


def modifications(cfg):
    return {k: v for k, v in cfg.items() if v != BASE[k]}


def merge(left, right, ancestor=BASE):
    changed = {k: v for k, v in right.items() if v != ancestor[k]}
    result = dict(left)
    for k, v in changed.items():
        if k in ("loop", "rewrite"):
            loops = dict(left[k])
            for target, count in v:
                require(target not in loops or loops[target] == count, "conflicting code edits")
                loops[target] = count
            result[k] = sorted([t, c] for t, c in loops.items())
        else:
            require(left[k] == ancestor[k] or left[k] == v, f"conflicting edit {k}")
            result[k] = v
    return validate(result)


def crossed(trainer, scorer):
    cfg = {k: (scorer if k in CPU else trainer)[k] for k in BASE}
    cfg["loop"] = sorted(
        [x for x in scorer["loop"] if x[0].startswith("tools/")]
        + [x for x in trainer["loop"] if not x[0].startswith("tools/")]
    )
    return validate(cfg)


def recipe(args, runtime, config):
    """Only these schedule/optimizer and execution choices may vary."""
    cfg = validate(config)
    args = list(args)
    runtime = dict(runtime)

    def set_flag(name, value):
        require(args.count(name) == 1, f"missing flag {name}")
        args[args.index(name) + 1] = str(value)

    set_flag("--total-steps", 16384 * cfg["rollouts"])
    set_flag("--num-envs", cfg["geometry"])
    set_flag("--bptt", 16384 // cfg["geometry"])
    for key, flag in FLAGS.items():
        if cfg[key] != BASE[key]:
            set_flag(flag, cfg[key])
    if cfg["gains"] != BASE["gains"]:
        numbers = cfg["gains"]
        set_flag("--muon-input-gains", ",".join([f"1x{x}" for x in numbers[:10]] + [f"108x{numbers[10]}"]))
    runtime["MP_ROLLOUT_PATH"] = cfg["rollout_path"]
    for key, flag in {
        "roll_pin": "MP_ROLL_PIN_WBLK",
        "roll_generic": "MP_ROLL_GENERIC",
        "bwd512": "MP_BWD_512",
        "skip_unused_jit": "MP_NO_MEGAKERNEL",
    }.items():
        if cfg[key]:
            runtime[flag] = "1"
    return args, runtime, 16384 * cfg["rollouts"]


def prepare_sources(tree, cfg):
    """Apply deterministic code operations to a fresh branch only, never the observer or environment."""
    validate(cfg)
    files = apply_changes(tree, cfg["rewrite"])
    # Line counts are unchanged by algebraic operations. Insert loop annotations next.
    by_file = {}
    for target, count in cfg["loop"]:
        name, number = target.rsplit(":", 1)
        by_file.setdefault(name, []).append((int(number), count))
    for name, items in by_file.items():
        file = tree / name
        require(file.resolve().is_relative_to(tree) and not file.is_symlink(), "unsafe patch path")
        lines = file.read_text().splitlines(keepends=True)
        for number, count in sorted(items, reverse=True):
            require(lines[number - 1].strip().startswith("for"), "loop moved")
            lines.insert(number - 1, f"#pragma unroll {count}\n")
        file.write_text("".join(lines))
        files.add(name)

    def once(name, old, new):
        file = tree / SCORER / name
        src = file.read_text()
        require(src.count(old) == 1, "scorer source drift")
        file.write_text(src.replace(old, new))
        files.add(str(SCORER / name))

    if cfg["projection"].startswith("fuse"):
        file = tree / SCORER / "policy.h"
        require(file.resolve() == file and file.is_relative_to(tree), "unsafe policy source")
        file.write_text(fusion.translate(file.read_text(), cfg["projection"]))
        files.add(str(SCORER / "policy.h"))
    elif cfg["projection"] == "runtime":
        once(
            "policy.h",
            "projection(n->W_blk[0], n->b_blk[0], x, q);",
            "mp_infer_gemm4_neon(n->W_blk[0], n->b_blk[0], x, 32, q, 96, 96, 32, 0);",
        )
    elif cfg["projection"].startswith("unroll"):
        factor = int(cfg["projection"][6:])
        once("projection.h", "unroll(disable)", f"unroll_count({factor})")
    if cfg["encoder"] == "dense":
        once(
            "policy.h",
            "for(int j=0;j<4;j++)\n            encode(&p->enc, i+j, obs+(i+j)*118, n->b_enc, x+j*32);",
            "mp_infer_gemm4_neon(n->W_enc, n->b_enc, obs + i*118, 118, x, 32, 32, 118, 1);",
        )
    file = "bench/metalswarm/candidate.json"
    seal(tree / file, cfg)
    files.add(file)
    return sorted(files)
