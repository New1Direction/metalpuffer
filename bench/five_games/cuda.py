"""Stock PufferLib 5.0 training at 64e4570. Run each command in its checkout.

The caller verifies the checkout and uses a fresh output folder per seed. A
build replaces ./puffer, so finish both recipes for one game before rebuilding.
"""
from __future__ import annotations

import configparser
import math
import os
import subprocess
import sys
from pathlib import Path

from verdict import GAMES


def linker_paths(work: Path) -> list[str]:
    """Use the existing CUDA checker's local aliases, e.g. for -lomp5 on Ubuntu."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cross-platform"))
    try:
        from runner import doctor
    finally:
        sys.path.pop(0)
    _, paths = doctor._library_checks(doctor.this_machine(), work)
    return paths


def build(checkout: Path, game: str, log: Path, library_paths=()) -> None:
    """The default build uses a CPU .h game, BF16 training and the game's encoder."""
    if game not in GAMES or not (checkout / "ocean" / game / f"{game}.h").is_file():
        raise ValueError(f"missing or unsupported CPU game: {game}")
    # build.sh also accepts these switches from the shell environment.
    env = os.environ.copy()
    for key in ("MODE", "PRECISION", "OUTPUT_NAME", "DEBUG", "NVCC_EXTRA"):
        env.pop(key, None)
    if library_paths:
        env["LIBRARY_PATH"] = os.pathsep.join(filter(None, [*library_paths, env.get("LIBRARY_PATH")]))
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as out:
        subprocess.run(["bash", "build.sh", game], cwd=checkout, env=env, check=True,
                       stdout=out, stderr=subprocess.STDOUT)
    if not (checkout / "puffer").is_file() or not os.access(checkout / "puffer", os.X_OK):
        raise OSError(f"build did not produce an executable puffer, see {log}")


def _ini(path):
    """Read the scalar section.key settings used by the five pinned games."""
    parser = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=("#", ";"))
    parser.optionxform = str
    try:
        with path.open() as source:
            parser.read_file(source)
    except configparser.Error as exc:
        raise ValueError(f"invalid PufferLib ini file: {path}") from exc
    return {f"{section}.{key}": value.strip("'\"")
            for section in parser.sections() for key, value in parser.items(section)}


def _recipe(checkout, game, seed, folder, steps, tuned):
    if game not in GAMES or type(tuned) is not bool:
        raise ValueError("expected a planned game and a boolean recipe choice")
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("PufferLib needs a nonnegative signed 32-bit seed")
    defaults = _ini(checkout / "config/default.ini")
    settings = {**defaults, **_ini(checkout / "config" / f"{game}.ini")}
    if settings["base.env_name"] != game:
        raise ValueError(f"wrong environment in {game}.ini")
    if type(steps) is not int or steps != int(settings["train.total_timesteps"]):
        raise ValueError(f"budget differs from {game}.ini")

    folder = folder.resolve()
    overrides = {
        "base.run_id": f"{'tuned' if tuned else 'default'}-{seed}",
        "base.seed": str(seed),
        "base.log_dir": str(folder / "logs"),
        "base.checkpoint_dir": str(folder / "checkpoints"),
        # run_train always saves the last epoch. The independent scorer evaluates it.
        "base.checkpoint_interval": "0",
        "base.eval_episodes": "0",
        "train.total_timesteps": str(steps),
    }
    if not tuned:
        for key in settings:
            if key.startswith(("policy.", "train.", "vec.")) and key not in overrides:
                if key not in defaults:
                    raise ValueError(f"no shared default for {key}")
                overrides[key] = defaults[key]
    unknown = overrides.keys() - settings.keys()
    if unknown:
        raise ValueError(f"undeclared PufferLib overrides: {sorted(unknown)}")
    settings.update(overrides)
    if int(settings["train.gpus"]) != 1 or int(settings["selfplay.enabled"]):
        raise ValueError("this protocol requires one GPU and no self-play")
    batch = int(settings["vec.total_agents"]) * int(settings["train.horizon"])
    if not 0 < batch <= steps:
        raise ValueError("the budget must fit at least one rollout")
    return overrides, settings, steps // batch * batch


def command(checkout: Path, game: str, seed: int, folder: Path, steps: int, tuned: bool) -> list[str]:
    """Pass the full game budget. PufferLib rounds down to complete rollouts."""
    overrides, _, _ = _recipe(checkout, game, seed, folder, steps, tuned)
    return [str(checkout.resolve() / "puffer"), "train", "--headless",
            *(f"--{key}={value}" for key, value in overrides.items())]


def _matches(expected, actual):
    if expected == actual:
        return True
    try:
        return float(expected) == float(actual)
    except (TypeError, ValueError):
        return False


def validate(checkout: Path, game: str, seed: int, folder: Path, steps: int, tuned: bool) -> Path:
    """Verify the resolved recipe and completed steps before passing weights to stock.c."""
    _, settings, total = _recipe(checkout, game, seed, folder, steps, tuned)
    run_id = settings["base.run_id"]
    log = Path(settings["base.log_dir"]) / game / f"{run_id}.ini"
    actual = _ini(log)
    for key, value in settings.items():
        if not _matches(value, actual.get(key)):
            raise ValueError(f"{log}: expected {key}={value}, got {actual.get(key)}")

    # log_history_bin_mean fixes the final bin to the last snapshot.
    for key in ("agent_steps", "uptime"):
        raw = actual.get(f"metrics.{key}", "")
        values = [float(v) for v in raw.split(",")] if raw else []
        if (not values or len(values) != int(settings["sweep.downsample"])
                or not all(math.isfinite(v) and v > 0 for v in values)
                or values != sorted(values)):
            raise ValueError(f"{log}: invalid {key} history")
        if key == "agent_steps" and values[-1] != total:
            raise ValueError(f"{log}: expected {total} agent steps, got {values[-1]}")

    root = Path(settings["base.checkpoint_dir"])
    final = root / game / run_id / f"{total:016d}.bin"
    if list(root.rglob("*.bin")) != [final] or not final.is_file():
        raise ValueError(f"expected only the final checkpoint at {final}")
    size = final.stat().st_size
    if not size or size % 4:
        raise ValueError(f"expected FP32 weights in {final}")
    return final
