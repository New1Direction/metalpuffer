"""Track B random search: sample trial configurations for either engine from configs/search_space.json.

Each parameter draws its own uniform number from a hash of (search seed, trial, parameter name), so:
- a trial is reproducible on any machine;
- trial i of both engines tests the same point wherever their spaces overlap;
- changing one parameter's range leaves every other draw unchanged.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Union

ENGINES = ("metalpuffer", "pufferlib")
SPACE_PATH = Path(__file__).resolve().parents[1] / "configs" / "search_space.json"
UNIT_BITS = 53
Value = Union[int, float, str]


def load_space(path: Path = SPACE_PATH) -> dict:
    with path.open() as f:
        return json.load(f)


def unit_draw(seed: int, trial: int, name: str) -> float:
    """A number in [0, 1) that depends only on (seed, trial, name)."""
    digest = hashlib.sha256(f"{seed}:{trial}:{name}".encode()).digest()
    return (int.from_bytes(digest[:8], "big") >> (64 - UNIT_BITS)) / float(1 << UNIT_BITS)


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def transform(spec: dict, u: float) -> Value:
    """Maps a uniform draw u in [0, 1) onto one parameter's distribution."""
    dist = spec["dist"]
    if dist == "choice":
        options = spec["options"]
        return options[min(int(u * len(options)), len(options) - 1)]
    lo, hi = spec["min"], spec["max"]
    if dist == "pow2":
        e_lo, e_hi = int(math.log2(lo)), int(math.log2(hi))
        if 2 ** e_lo != lo or 2 ** e_hi != hi:
            raise ValueError(f"pow2 bounds must be powers of two, got {lo}..{hi}")
        return 2 ** (e_lo + min(int(u * (e_hi - e_lo + 1)), e_hi - e_lo))
    if dist == "int_uniform":
        return lo + min(int(u * (hi - lo + 1)), hi - lo)
    if dist == "uniform":
        return lo + u * (hi - lo)
    if dist == "log_uniform":
        return math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
    if dist == "logit_uniform":
        x = _logit(lo) + u * (_logit(hi) - _logit(lo))
        return 1.0 / (1.0 + math.exp(-x))
    raise ValueError(f"unknown distribution {dist!r}")


def _draw(space: dict, trial: int, name: str, spec: dict) -> Value:
    return transform(spec, unit_draw(space["search_seed"], trial, name))


def raw_minibatch(space: dict, trial: int) -> int:
    """The minibatch size as drawn, before the cap at one rollout."""
    return int(_draw(space, trial, "minibatch_size", space["shared"]["minibatch_size"]))


def sample_trial(space: dict, engine: str, trial: int) -> dict[str, Value]:
    """Parameter name -> value for one trial of one engine, after the repairs the space declares."""
    if engine not in ENGINES:
        raise ValueError(f"unknown engine {engine!r} (expected one of {ENGINES})")
    params: dict[str, Value] = {name: _draw(space, trial, name, spec) for name, spec in space["shared"].items()}
    for name, specs in space["per_engine"].items():
        params[name] = _draw(space, trial, name, specs[engine])
    for name, spec in space[f"{engine}_only"].items():
        params[name] = _draw(space, trial, name, spec)
    batch = int(params["total_agents"]) * int(params["horizon"])
    params["minibatch_size"] = min(int(params["minibatch_size"]), batch)
    return params


def _fmt(value: Value) -> str:
    if isinstance(value, float):
        return f"{value:.7g}"
    return str(value)


def engine_args(space: dict, engine: str, params: dict[str, Value]) -> list[str]:
    """The command-line arguments that apply one trial's parameters to an engine."""
    pairs: list[tuple[str, Value]] = []
    for name, spec in space["shared"].items():
        key = spec[engine]
        if key is not None:
            pairs.append((key, params[name]))
    for name, specs in space["per_engine"].items():
        pairs.append((specs[engine]["key"], params[name]))
    for name, spec in space[f"{engine}_only"].items():
        pairs.append((spec["key"], params[name]))
    if engine == "pufferlib":
        return [f"--{key}={_fmt(value)}" for key, value in pairs]
    batch = int(params["total_agents"]) * int(params["horizon"])
    pairs.append(("--minibatches", batch // int(params["minibatch_size"])))
    return [part for key, value in pairs for part in (key, _fmt(value))]
