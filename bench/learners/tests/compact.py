#!/usr/bin/env python3
"""Leaving out inputs that FourRooms never fills must not change one byte of any policy, game or score.

FourRooms fills 40 of the 96 input columns. Each case trains twice, once storing only those 40 and once with
--no-compact-inputs, and compares whole checkpoints. A column wrongly left out would change the full run only.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isolation import ROOT, invoke
from kernel_lab import fingerprint
from warm import RECIPE, train

CASES = {
    "recipe": ["--steps-per-learner", 60_000],
    "part of a row": ["--steps-per-learner", 7_003, "--envs-per-learner", 5],
    "four minibatches": ["--steps-per-learner", 16_384, "--minibatches", 4],
    "two layers of 64, fp32": ["--steps-per-learner", 8_192, "--hidden", 64, "--layers", 2, "--fp32"],
    "weight decay": ["--steps-per-learner", 16_384, "--weight-decay", 0.01],
    "levels built inside the rollout": ["--steps-per-learner", 16_384, "--no-warm-levels"],
    "one policy at a time": ["--steps-per-learner", 8_192, "--sequential"],
}
MANY = list(range(5000, 5000+160))      # a population this large uses other gradient tiles
OFF = {
    "recurrent": ["--arch", "mingru"], "objects encoder": ["--encoder", "objects"],
    "first person": ["--obs", "first-person"], "muon": ["--optimizer", "muon"],
}


def compare(root):
    for name, extra in CASES.items():
        for seeds in ([67, 0x80000043, 113, 775], MANY):
            if len(seeds) > 4 and "--sequential" in extra:
                continue
            folder = root/f"{name}-{len(seeds)}"
            small, a = train(Path(f"{folder}-small"), extra, seeds)
            full, b = train(Path(f"{folder}-full"), [*extra, "--no-compact-inputs"], seeds)
            assert small[0]["stored_inputs"] == 40 and full[0]["stored_inputs"] == 96, name
            assert small[0]["planned_bytes"] < full[0]["planned_bytes"], name
            assert a == b, (name, len(seeds))
            assert fingerprint(small) == fingerprint(full), name


def resume(root):
    """A checkpoint keeps the usual layout, so either way of training can continue it and score it."""
    steps = ["--steps-per-learner", 60_000]
    whole = train(root/"whole", [*steps, "--eval-at", 30_000])[1]
    train(root/"cut", [*steps, "--stop-at", 30_000])
    for name, flags in (("small", []), ("full", ["--no-compact-inputs"])):
        assert whole == train(root/f"resumed-{name}", [*steps, "--resume-dir", root/"cut", *flags])[1], name
    scored = invoke([*RECIPE, *steps, "--mode", "eval", "--resume-dir", root/"whole", "--seed", 67])
    row = next(r for r in scored if r["type"] == "policy")
    assert scored[0]["stored_inputs"] == 96 and row["eval_digest"] == whole[67]["eval"]


def memory():
    """Scoring borrows the memory of the training inputs. Storing fewer inputs must not end that."""
    shape = ["--steps-per-learner", 750_000, "--learners", 1_000, "--eval-episodes", 100, "--dry-run"]
    def planned(*extra):
        text = subprocess.run(["./metalpuffer", *map(str, [*RECIPE, *shape, *extra]), "--jsonl", "-"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout
        return json.loads(text.splitlines()[0])
    small, full = planned(), planned("--no-compact-inputs")
    assert full["evaluation_reuses_activations"] and small["evaluation_reuses_activations"]
    assert small["planned_bytes"] < .8*full["planned_bytes"], (small["planned_bytes"], full["planned_bytes"])


def elsewhere(root):
    for name, extra in OFF.items():
        rows = invoke([*RECIPE, "--steps-per-learner", 1_024, "--learners", 2, *extra])
        assert rows[0]["stored_inputs"] == rows[0]["inputs"], name
    rows = invoke([*RECIPE, "--steps-per-learner", 1_024, "--learners", 2, "--dump", root/"dump"])
    assert rows[0]["stored_inputs"] == 96, "a dump shows the ordinary layout"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        compare(root)
        resume(root)
        elsewhere(root)
    memory()
    print(f"PASS {len(CASES)} training shapes at two sizes, resume and scoring are byte-identical")
