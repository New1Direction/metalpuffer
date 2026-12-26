#!/usr/bin/env python3
"""Show that every learner in one large process trains alone.

    python3 bench/learners/tests/independence.py --task 4 --learners 10000

A short run of the published recipe saves one checkpoint per learner. Each
holds that learner's weights, optimizer state, games and random-number state.
The test then checks three things.

1. No two learners share weights, optimizer state or a random stream, and every
   learner has its own evaluation result.
2. Learners trained alone, and in a group of 512, end with the same bytes.
3. After a change to one learner's optimizer state, only that learner differs.
"""
import argparse
import hashlib
import json
import struct
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"bench/learners"))
import memwatch
from campaign import PRIMARY, TASKS
from quality import FILE, flags

FIRST = 54_000_001
ENVS = 16
CUT, END = 2_500, 4_548     # both end inside a rollout
GROUP = 512
HEADER, HYPER, STATS = 64, 64, 80
PARAMS_AT, CHECKSUM_AT = 52, 56
WORLD = 1368                # sizeof(mg::World), which starts with its PCG64 state
RECIPES = json.loads(FILE.read_text())


def fnv(data):
    h = 14695981039346656037
    for byte in data:
        h = ((h^byte)*1099511628211) & (2**64-1)
    return h


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Checkpoint:
    """One learner's saved state, in the order written by src/learners/storage.hpp."""

    def __init__(self, path):
        self.raw = path.read_bytes()
        params = struct.unpack_from("<i", self.raw, PARAMS_AT)[0]*4
        self.weights_at = HEADER+HYPER+STATS
        self.momentum_at = self.weights_at+params
        self.variance_at = self.momentum_at+params
        self.worlds_at = self.variance_at+params
        self.streams_at = self.worlds_at+ENVS*WORLD

    def optimizer(self):
        return self.raw[self.momentum_at:self.worlds_at]

    def weights(self):
        return self.raw[self.weights_at:self.momentum_at]

    def level_streams(self):
        """PCG64 state and increment of each game. Each increment selects its own stream."""
        starts = range(self.worlds_at, self.streams_at, WORLD)
        return [struct.unpack_from("<QQQQ", self.raw, s) for s in starts]

    def draws(self):
        return [struct.unpack_from("<II", self.raw, self.streams_at+8*e)[1] for e in range(ENVS)]


def train(task, seed, count, stop, folder, *extra):
    """Run the published recipe and return its records."""
    log = folder.with_suffix(".jsonl")
    command = ["./metalpuffer", *flags(RECIPES, task, seed, count), "--stop-at", stop,
               "--save-dir", folder, "--jsonl", "-", *extra]
    done = memwatch.watch(command, log, timeout=300)
    if done["rc"] or done["stopped"]:
        raise SystemExit(f"{count} learners: {done['stopped'] or done['error']}")
    with log.open() as f:
        rows = [json.loads(line) for line in f]
    log.unlink()
    assert rows[-1]["type"] == "summary" and rows[-1]["faults"] == 0
    return rows


def results(rows, count):
    found = [r for r in rows if r["type"] == "policy"]
    assert [r["learner"] for r in found] == list(range(count)), "one result per learner"
    assert all(r["eval_episodes"] == 100 for r in found)
    return {r["seed"]: (r["weight_digest"], r["eval_digest"], r["eval_success"]) for r in found}


def path(folder, seed):
    return folder/f"seed-{seed}.ckpt"


def distinct(folder, seeds, decisions):
    """Count what the learners own. Any sharing makes a set smaller than the population."""
    weights, optimizers, increments, states = set(), set(), set(), set()
    for seed in seeds:
        c = Checkpoint(path(folder, seed))
        weights.add(sha(c.weights()))
        optimizers.add(sha(c.optimizer()))
        assert sum(c.draws()) == decisions, "every decision used one draw of this learner's own stream"
        for state in c.level_streams():
            states.add(state)
            increments.add(state[2:])
    n = len(seeds)
    assert len(weights) == len(optimizers) == n
    assert len(increments) == len(states) == n*ENVS
    return dict(weights=len(weights), optimizer_states=len(optimizers), level_streams=len(increments))


def compare(task, folder, seeds, population, work):
    """Retrain some learners alone and one block of 512. Compare whole checkpoints."""
    edges = (0, 1, 2047, 2048, 4095, 4096, 8191, 8192, 9999, len(seeds)-1)
    alone = sorted({i for i in edges if i < len(seeds)})
    jobs = [(seeds[i], 1) for i in alone]
    if len(seeds) > GROUP:
        jobs.append((seeds[-GROUP], GROUP))
    for first, count in jobs:
        with tempfile.TemporaryDirectory(dir=work) as d:
            small = Path(d)/"small"
            again = results(train(task, first, count, CUT, small), count)
            for seed in range(first, first+count):
                assert path(small, seed).read_bytes() == path(folder, seed).read_bytes(), seed
                assert again[seed] == population[seed], seed
    return dict(alone=len(alone), in_group=GROUP if len(seeds) > GROUP else 0)


def disturb(file):
    """Change one optimizer value and repair the checksum."""
    c = Checkpoint(file)
    data = bytearray(c.raw)
    # The last value is an action bias in the output layer, which always learns.
    at = c.variance_at-4*8
    struct.pack_into("<f", data, at, struct.unpack_from("<f", data, at)[0]+0.5)
    struct.pack_into("<Q", data, CHECKSUM_AT, 0)
    struct.pack_into("<Q", data, CHECKSUM_AT, fnv(data))
    file.write_bytes(data)


def spill(task, folder, seeds, work):
    """Continue twice from the same point, once with one learner's momentum changed."""
    def resume():
        with tempfile.TemporaryDirectory(dir=work) as d:
            out = Path(d)/"resumed"
            train(task, seeds[0], len(seeds), END, out, "--resume-dir", folder)
            return [sha(path(out, s).read_bytes()) for s in seeds]
    target = len(seeds)*2//3
    clean = resume()
    disturb(path(folder, seeds[target]))
    changed = [i for i, (a, b) in enumerate(zip(clean, resume())) if a != b]
    assert changed == [target], changed[:10]
    return dict(changed_learner=target, unchanged=len(seeds)-1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", type=int, choices=PRIMARY, default=4)
    p.add_argument("--learners", type=int, default=10_000)
    p.add_argument("--work", type=Path, help="folder for about 1.5 GB of temporary checkpoints")
    options = p.parse_args()
    seeds = list(range(FIRST, FIRST+options.learners))
    with tempfile.TemporaryDirectory(dir=options.work) as d:
        work = Path(d)
        folder = work/"population"
        rows = train(options.task, FIRST, len(seeds), CUT, folder)
        initial = {r["weight_digest"] for r in rows if r["type"] == "initial"}
        assert len(initial) == len(seeds), "every learner starts from its own weights"
        population = results(rows, len(seeds))
        report = dict(task=TASKS[options.task], learners=len(seeds), individual_results=len(population),
                      distinct=distinct(folder, seeds, CUT),
                      same_bytes=compare(options.task, folder, seeds, population, work),
                      isolation=spill(options.task, folder, seeds, work), passed=True)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
