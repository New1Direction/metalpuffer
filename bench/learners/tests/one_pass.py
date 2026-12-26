#!/usr/bin/env python3
"""Running a whole learning pass in one dispatch must not change one byte of any policy, game or score.

Each case trains 160 policies four times: with separate stages (--one-pass 0) and at levels 1, 2 and 3. It compares
whole checkpoints, which hold the weights and the optimizer state. Smaller populations never use the new path.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isolation import invoke
from kernel_lab import fingerprint
from warm import RECIPE, train

SEEDS = list(range(7000, 7000+160))
CASES = {
    "recipe": (3, ["--steps-per-learner", 40_000]),
    "part of a rollout": (3, ["--steps-per-learner", 7_003]),
    "games that do not fill a row": (3, ["--steps-per-learner", 7_003, "--envs-per-learner", 5]),
    "one pass": (3, ["--steps-per-learner", 16_384, "--epochs", 1]),
    "four passes, long rollout": (3, ["--steps-per-learner", 30_001, "--epochs", 4, "--horizon", 256]),
    "all 96 inputs": (3, ["--steps-per-learner", 16_384, "--no-compact-inputs"]),
    "levels built inside the rollout": (3, ["--steps-per-learner", 16_384, "--no-warm-levels"]),
    "another game": (3, ["--steps-per-learner", 16_384, "--env", "minigrid-doorkey-8x8"]),
    "a game with moving parts": (3, ["--steps-per-learner", 16_384, "--env", "minigrid-dynamicobstacles"]),
    "weight decay": (2, ["--steps-per-learner", 16_384, "--weight-decay", 0.01]),
    "muon": (2, ["--steps-per-learner", 16_384, "--optimizer", "muon"]),
    "four minibatches": (0, ["--steps-per-learner", 16_384, "--minibatches", 4]),
    "RGB with a large input row": (0, ["--steps-per-learner", 512, "--horizon", 16, "--envs-per-learner", 4, "--obs", "rgb"]),
    "fp32": (0, ["--steps-per-learner", 8_192, "--fp32"]),
    "two layers": (0, ["--steps-per-learner", 8_192, "--layers", 2]),
    "recurrent": (0, ["--steps-per-learner", 8_192, "--arch", "mingru"]),
}


def invalid_levels():
    for value in ("-1", "4", "1.5", "2x"):
        rows = invoke([*RECIPE, "--steps-per-learner", 1024, "--learners", 160, "--one-pass", value, "--dry-run"], expect=2)
        assert "one-pass" in rows or "Invalid integer" in rows, (value, rows)


def compare(root):
    for name, (highest, extra) in CASES.items():
        old, a = train(root/f"{name}-0", [*extra, "--one-pass", 0], SEEDS)
        assert old[0]["one_pass"] == 0, name
        for level in (1, 2, 3):
            new, b = train(root/f"{name}-{level}", [*extra, "--one-pass", level], SEEDS)
            assert new[0]["one_pass"] == min(level, highest), (name, level, new[0]["one_pass"])
            assert a == b, (name, level)
            assert fingerprint(old) == fingerprint(new), (name, level)


def resume(root):
    """Either way of training can continue a checkpoint of the other."""
    steps = ["--steps-per-learner", 40_000]
    whole = train(root/"whole", [*steps, "--eval-at", 20_000, "--one-pass", 0], SEEDS)[1]
    train(root/"cut", [*steps, "--stop-at", 20_000], SEEDS)
    for level in (0, 3):
        assert whole == train(root/f"resumed-{level}", [*steps, "--resume-dir", root/"cut", "--one-pass", level], SEEDS)[1], level


def optimizer_transfer(root):
    """Replacing the last Muon or weight-decayed policy must keep the compiled layout and passes."""
    # At two learners only the input packing can change. At 128 the fused update can change too.
    for count, optimizer, decay in ((2, "muon", 0), (128, "muon", 0), (128, "adamw", 0.01)):
        settings = root/f"{optimizer}.csv"
        with settings.open("w") as f:
            for i in range(count):
                opt, wd = (optimizer, decay) if i == count-1 else ("adamw", 0)
                print(61000+i, opt, 1, 1, .005, .01, .2, .99, .95, .5, .5, wd, .9, .999, 1e-8, .95, sep=",", file=f)
        args = ["--env", "minigrid-fourrooms", "--envs-per-learner", 5, "--hidden", 32, "--layers", 1,
                "--horizon", 16, "--epochs", 2, "--steps-per-learner", 437, "--fp16", "--eval-episodes", 2,
                "--parallel-sweep", "--strategy", "pbt", "--rounds", 2, "--learners", count, "--hyper-file", settings]
        rows = invoke(args)
        assert rows[0]["one_pass"] == (2 if count == 128 else 0)
        assert any(r["type"] == "lineage" and r["seed"] == 61000+count-1 for r in rows)
        final = [r for r in rows if r["type"] == "trial" and r["round"] == 1]
        assert len(final) == count
        assert all(r["hyper"]["optimizer"] == "adamw" and r["hyper"]["weight_decay"] == 0 for r in final)
        reference = invoke([*args, "--one-pass", 0, "--no-compact-inputs"])
        assert search_results(rows) == search_results(reference), (count, optimizer)


def search_results(rows):
    return [{k: v for k, v in r.items() if not k.endswith(("_s", "_ns")) and k != "planned_bytes"}
            for r in rows if r["type"] not in ("config", "ready", "summary", "stage", "interval")]


def search():
    """Evolution moves policies between slots and changes their settings while it trains."""
    args = [*RECIPE, "--steps-per-learner", 16_384, "--learners", 160, "--seed", 9000, "--parallel-sweep",
            "--strategy", "evolution", "--rounds", 3]
    a, b = search_results(invoke([*args, "--one-pass", 0])), search_results(invoke(args))
    assert a and a == b


if __name__ == "__main__":
    invalid_levels()
    with tempfile.TemporaryDirectory() as tmp:
        compare(Path(tmp))
        resume(Path(tmp))
        optimizer_transfer(Path(tmp))
    search()
    print(f"PASS {len(CASES)} training shapes at three levels, resume, PBT and evolution search are byte-identical")
