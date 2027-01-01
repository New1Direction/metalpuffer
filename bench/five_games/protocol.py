"""Pinned inputs, shared settings and the plugin parity gate for Plan B."""
import configparser
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess

import verdict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = "https://github.com/PufferAI/PufferLib.git"
RECIPE = HERE / "recipe.json"
PLAN = json.loads(RECIPE.read_text())
GAMES = verdict.GAMES
EXT = ".dylib" if platform.system() == "Darwin" else ".so"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(root, *args):
    return subprocess.check_output(["git", "-C", root, *args], text=True).strip()


def settings(checkout, game=None):
    config = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=("#",))
    for name in (["default", game] if game else ["default"]):
        with (checkout / "config" / (name + ".ini")).open() as f:
            config.read_file(f)
    return config


def seeds(game, arm):
    first = PLAN["games"][game]["first"] + PLAN["seed_offsets"][arm]
    return range(first, first + PLAN["policies"])


def check_recipe():
    digest = sha(RECIPE)
    if f"`{digest}`" not in (HERE / "PLAN.md").read_text():
        raise ValueError("recipe differs from PLAN.md")
    if tuple(PLAN["games"]) != GAMES or PLAN["policies"] != verdict.SEEDS:
        raise ValueError("games or policy count differ from the decision rule")
    block = [s for g in GAMES for a in PLAN["seed_offsets"] for s in seeds(g, a)]
    if len(block) != len(set(block)):
        raise ValueError("overlapping seed blocks")


def checkout():
    """Only fetch into our own directory. A supplied checkout is read as-is."""
    check_recipe()
    pin = PLAN["pufferlib"]
    source = Path(os.environ.get("PUFFERLIB", HERE / "work/PufferLib")).resolve()
    if "PUFFERLIB" not in os.environ and not (source / ".git").exists():
        subprocess.run(["git", "init", "-q", source], check=True)
        git(source, "remote", "add", "origin", SOURCE)
    if "PUFFERLIB" not in os.environ and not (source / "src/pufferenv.h").exists():
        git(source, "fetch", "--depth=1", "--filter=blob:none", "origin", pin)
        git(source, "sparse-checkout", "set", "src", "vendor", "config",
            *(f"ocean/{g}" for g in GAMES))
        git(source, "checkout", "--detach", pin)
    if git(source, "rev-parse", "HEAD") != pin or git(source, "status", "--porcelain", "-uno"):
        raise ValueError(f"expected clean PufferLib at {pin} in {source}")
    if sha(source / "config/default.ini") != PLAN["default_ini_sha256"]:
        raise ValueError("unexpected default.ini")
    for game in GAMES:
        config = settings(source, game)
        if int(config["train"]["total_timesteps"]) != PLAN["games"][game]["steps"]:
            raise ValueError(f"{game}: budget differs from pinned upstream")
    return source


def compile_game(source, game, folder, cc):
    folder.mkdir()
    # Same two layers of env parameters used by puf_ini_load_env.
    params = settings(source, game)["env"]
    (folder / "kwargs.h").write_text("".join(
        f'dict_set(&kwargs, "{key}", {float(value)!r});\n' for key, value in params.items()))
    flags = [*cc, "-O2", "-std=gnu11", "-ffp-contract=off", "-I", HERE / "headless",
             "-I", source / "src", "-I", source / "ocean", "-I", source / "ocean/asteroids",
             "-I", folder, "-DGAME=" + game]
    shared = "-dynamiclib" if EXT == ".dylib" else "-shared"
    for name, args in [
        ("plugin" + EXT, [shared, "-fPIC", HERE / "ocean.c"]),
        ("parity", [HERE / "parity.c", "-ldl"]),
        ("score", [HERE / "score.c", HERE / "ocean.c", HERE / "stock.c"]),
    ]:
        subprocess.run([*flags, *args, "-lm", "-o", folder / name], check=True)


def preflight(source, folder):
    """Build from source and compare all five actual shared libraries before any training."""
    folder.mkdir()
    cc = shlex.split(os.environ.get("CC", "cc"))
    evidence = {"pufferlib": PLAN["pufferlib"], "recipe": sha(RECIPE),
                "compiler": subprocess.check_output(cc + ["--version"], text=True).splitlines()[0],
                "platform": platform.platform(), "games": {}}
    for game in GAMES:
        build = folder / game
        compile_game(source, game, build, cc)
        plugin = build / ("plugin" + EXT)
        data = json.loads(subprocess.check_output([build / "parity", plugin, str(PLAN["parity_steps"]),
                                                   str(PLAN["parity_seed"])], timeout=600))
        if (data["steps"] < PLAN["parity_steps"] or data["seed"] != PLAN["parity_seed"]
                or data["episodes"] < 1):
            raise ValueError(f"{game}: incomplete parity check")
        evidence["games"][game] = dict(data, plugin=sha(plugin), scorer=sha(build / "score"))
        print(f'{game}: {data["steps"]:,} matching decisions, {data["episodes"]} episode boundaries', flush=True)
    return evidence
