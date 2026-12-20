"""All job identities and native arguments are deterministic from the frozen plan."""

from __future__ import annotations
from itertools import permutations
import random
from pathlib import Path

from common import BUILD, CONFIG, read, require
from overlay import PLUGIN

P = read(CONFIG / "protocol.json")
ARMS = read(CONFIG / "arms.json")


def recipe(backend, name):
    arm = ARMS[backend]
    if name == "A":
        return ARMS["common"].copy()
    if name == "H":
        name = arm["anchor"]
    return {**ARMS["common"], **arm["base"], **arm["candidates"][name]}


def schedule(backend, phase, winner=None):
    rng = random.Random(P["order_seed"])
    menu = list(ARMS[backend]["candidates"])
    if phase in ("smoke", "tuning"):
        if phase == "smoke":
            menu.insert(0, "A")
        rng.shuffle(menu)
        pairs = [
            (name, seed)
            for i, seed in enumerate(P[phase])
            for name in menu[i:] + menu[:i]
        ]
    elif phase in ("confirm", "thermal"):
        require(winner in menu, "no valid selection")
        if phase == "confirm":
            seeds = list(
                range(P["confirm_start"], P["confirm_start"] + P["confirm_count"])
            )
            orders = list(permutations("ABH")) * 5
            rng.shuffle(orders)
            rng.shuffle(seeds)
            pairs = [
                (name, seed)
                for seed, order in zip(seeds, orders, strict=True)
                for name in order
            ]
        else:
            order = list("ABH")
            rng.shuffle(order)
            pairs = [
                (name, P["thermal_start"] + i)
                for name in order
                for i in range(P["thermal_count"])
            ]
    elif phase == "development":
        pairs = [("A", P[phase][0]), ("H", P[phase][1])]
    else:
        raise ValueError(phase)
    return [job(backend, phase, arm, seed, winner) for arm, seed in pairs]


def job(backend, phase, arm, seed, winner=None):
    config = recipe(backend, winner if arm == "B" else arm)
    batch = config["envs"] * config["horizon"]
    require(batch == P["batch"] and batch % config["minibatch"] == 0, "batch geometry")
    limit = P["anchor_budget"] if arm == "H" else P["budget"]
    if phase in ("development", "smoke"):
        limit = P["smoke_rollouts"] * batch
    budgets = sorted({b for b in P["cadence"] if b <= limit} | {limit})
    if phase == "thermal":
        budgets = [limit]
    steps = (limit // batch) * batch
    return {
        "id": f"{phase}-{arm}-{seed}",
        "phase": phase,
        "arm": arm,
        "config": config,
        "seed": seed,
        "backend": backend,
        "eval_seed": seed + P["eval_seed_offset"],
        "budgets": budgets,
        "steps": steps,
        "updates": (steps // batch)
        * int(config["replay_ratio"] * batch / config["minibatch"]),
        "config_name": winner if arm == "B" else arm,
    }


def boundaries(j):
    return sorted({b // P["batch"] for b in j["budgets"]} | {P["steady_skip_rollouts"]})


def mode(j):
    return "matched" if j["arm"] == "A" else "native"


def cmd(j, work: Path):
    c = j["config"]
    train = (
        "gamma",
        "gae_lambda",
        "clip_coef",
        "vf_coef",
        "ent_coef",
        "max_grad_norm",
        "vf_clip_coef",
    )
    m = mode(j)
    if j["backend"] == "metal":
        args = [
            BUILD / m / "trainer",
            "--env-metal",
            PLUGIN,
            "--arch",
            "mingru",
            "--num-envs",
            c["envs"],
            "--bptt",
            c["horizon"],
            "--layers",
            c["layers"],
            "--hidden",
            c["hidden"],
            "--epochs",
            1,
            "--minibatches",
            P["batch"] // c["minibatch"],
            "--total-steps",
            j["steps"],
            "--seed",
            j["seed"],
            "--no-tui",
            "--log",
            work / "train.jsonl",
            "--save",
            work / "ck",
            "--clamp-rewards",
            "--gae-recompute",
            "--no-adv-norm",
            "--opt",
            "muon",
            "--lr-schedule",
            "cosine",
            "--muon-momentum",
            c["momentum"],
            "--muon-lr",
            c["learning_rate"],
            "--lr",
            c.get("bias_lr", c["learning_rate"]),
            "--" + c["precision"],
        ]
        for k in train:
            args += ["--" + k.replace("_", "-"), c[k]]
        args += ["--init", "uniform"] if m == "matched" else ["--m4-maxout"]
        return list(map(str, args)), BUILD / m
    params = {
        **{k: c[k] for k in train},
        **{
            k: c[k]
            for k in (
                "learning_rate",
                "momentum",
                "replay_ratio",
                "minibatch",
                "horizon",
            )
        },
        "total_timesteps": j["steps"],
    }
    params["minibatch_size"] = params.pop("minibatch")
    args = [
        BUILD / "cuda" / ("puffer_" + m),
        "train",
        "--headless",
        "--base.eval_episodes=0",
        "--sweep.downsample=64",
        f"--base.seed={j['seed']}",
        f"--base.run_id={j['id']}",
        f"--base.checkpoint_dir={work / 'checkpoints'}",
        f"--base.log_dir={work / 'logs'}",
        f"--base.async={c['async']}",
        f"--policy.num_layers={c['layers']}",
        f"--policy.hidden_size={c['hidden']}",
        f"--vec.total_agents={c['envs']}",
    ]
    args.extend(f"--train.{k}={v}" for k, v in params.items())
    return list(map(str, args)), BUILD / "cuda"


def source_file(j, work, steps):
    if j["backend"] == "metal":
        return work / f"ck.{steps:012d}"
    return work / "checkpoints/breakout" / j["id"] / f"{steps:016d}.bin"
