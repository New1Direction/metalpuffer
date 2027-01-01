"""Rebuild every score and the final decision from the registered episode rows."""
import csv
import json
import math
from statistics import fmean

import verdict
from protocol import GAMES, HERE, PLAN, RECIPE, ROOT, git, seeds, sha

TARGETS = HERE / "targets.json"


def save(path, data):
    pending = path.with_suffix(".partial")
    pending.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def score_file(path, game):
    first, count = PLAN["evaluation_seed"], PLAN["episodes"]
    tasks = [[] for _ in range(2 if game == "drone" else 1)]
    with path.open(newline="") as f:
        rows = csv.reader(f)
        if next(rows, None) != ["seed", "task", "steps", "score"]:
            raise ValueError(f"{path}: missing episode header")
        for i, (seed, task, steps, value) in enumerate(rows):
            seed, task, steps, value = int(seed), int(task), int(steps), float(value)
            if (seed != first + i or not 0 <= task < len(tasks) or not math.isfinite(value)
                    or not 1 <= steps <= PLAN["episode_limit"]):
                raise ValueError(f"{path}: invalid episode {i}")
            if game == "enduro" and not (value.is_integer() and 0 <= value <= 10):
                raise ValueError(f"{path}: invalid day count")
            tasks[task].append(value)
    if sum(map(len, tasks)) != count or not all(tasks):
        raise ValueError(f"{path}: incomplete set of episodes or tasks")
    return fmean(fmean(group) for group in tasks)


def metadata(folder, stage):
    meta = json.loads((folder / "run.json").read_text())
    if (meta["stage"] != stage or meta["recipe"] != sha(RECIPE)
            or meta["pufferlib"] != PLAN["pufferlib"] or set(meta["games"]) != set(GAMES)):
        raise ValueError(f"{folder}: unexpected run, recipe or games")
    for game, entry in meta["games"].items():
        if (entry["steps"] < PLAN["parity_steps"] or entry["seed"] != PLAN["parity_seed"]
                or entry["episodes"] < 1):
            raise ValueError(f"{game}: missing parity")
    return meta


def record(folder, game, arm, seed):
    row = json.loads((folder / "result.json").read_text())
    if ((row["game"], row["arm"], row["seed"]) != (game, arm, seed)
            or type(row["ok"]) is not bool or (not row["ok"] and not row.get("error"))):
        raise ValueError(f"{folder}: mismatched record")
    return row


def score(folder, game, arm, seed):
    row = record(folder, game, arm, seed)
    if not row["ok"]:
        return None
    if arm in ("main", "breakout", "untrained") and sha(folder / "net.mpw") != row["policy_sha256"]:
        raise ValueError(f"{folder}: changed MetalPuffer policy")
    path = folder / "episodes.csv"
    if sha(path) != row["episodes_sha256"] or score_file(path, game) != row["score"]:
        raise ValueError(f"{folder}: saved score and episodes disagree")
    return row["score"]


def block(root, game, arm):
    slots = {p.name for p in (root / game / arm).iterdir() if p.is_dir()}
    if slots != set(map(str, seeds(game, arm))):
        raise ValueError(f"{game} {arm}: missing or extra seed directories")
    return [score(root / game / arm / str(seed), game, arm, seed) for seed in seeds(game, arm)]


def calibration(folder):
    meta = metadata(folder, "calibrate")
    games = {}
    for game in GAMES:
        random = score(folder / game / "random", game, "random", PLAN["evaluation_seed"])
        untrained = block(folder, game, "untrained")
        stock = block(folder, game, "stock")
        tuned = block(folder, game, "tuned")
        games[game] = dict(random=random, untrained=untrained, stock=stock, tuned=tuned,
                           **verdict.calibrate(untrained, stock))
    return dict(recipe=meta["recipe"], pufferlib=meta["pufferlib"], commit=meta["commit"],
                sources=meta["sources"], games=games)


def frozen(folder):
    data = calibration(folder)
    name = TARGETS.relative_to(ROOT)
    committed = json.loads(git(ROOT, "show", f"HEAD:{name}"))
    if committed != data or json.loads(TARGETS.read_text()) != data:
        raise ValueError("calibration records differ from the committed targets")
    return data


def report(targets, results):
    meta = metadata(results, "train")
    if meta["targets"] != sha(TARGETS) or meta["sources"] != targets["sources"]:
        raise ValueError("training used different targets or source files")
    main = {}
    games = {}
    for game, baseline in targets["games"].items():
        target = baseline["target"]
        arms = {}
        for arm in ("untrained", "stock", "tuned", "main", "breakout"):
            scores = baseline[arm] if arm in baseline else block(results, game, arm)
            arms[arm] = dict(verdict.judge(target, scores), scores=scores)
        main[game] = arms["main"]
        games[game] = dict(target=target, reason=baseline["reason"], random=baseline["random"], arms=arms)
    return dict(games=games, learned=sum(r["learned"] for r in main.values()),
                passed=verdict.general(main), commit=meta["commit"], recipe=meta["recipe"])
