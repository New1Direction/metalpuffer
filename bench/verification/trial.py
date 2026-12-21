#!/usr/bin/env python3
"""One fixed eligibility battery followed by ten balanced training pairs."""

from __future__ import annotations
import argparse
import contextlib
import json
import math
from pathlib import Path
import random
from statistics import median
import time
import traceback

from oracle import HERE, ORIGINAL, QUEUE, ROOT, cases, dump, require, sha
from run import standalone, train


def read(f):
    return json.loads(f.read_text())


def binary(root, k):
    if k == 0:
        return QUEUE
    folder = root / f"t{k}/build"
    return folder / ("verify" if (folder / "verify").is_file() else "queue")


def check_corpus(root, n, target):
    base = root / "baseline"
    target.mkdir(exist_ok=False)
    results = []
    for name, spec, seed in cases(base):
        file = target / (name + ".csv.gz")
        start = time.monotonic_ns()
        try:
            result = standalone(binary(root, n), spec, seed, file)
            done = time.monotonic_ns()
            expected = base / "oracle" / file.name
            result.update(
                case=name,
                elapsed_ns=done - start,
                identical=file.read_bytes() == expected.read_bytes(),
            )
        except Exception:
            result = dict(
                case=name,
                elapsed_ns=time.monotonic_ns() - start,
                identical=False,
                error=traceback.format_exc(),
            )
        if not result["identical"]:
            print("FAIL", name, result, flush=True)
        results.append(result)
        dump(target / (name + ".json"), result)
    failures = [r["case"] for r in results if not r["identical"]]
    print(
        "identity",
        len(results) - len(failures),
        "/",
        len(results),
        "mismatches",
        failures,
        flush=True,
    )
    return failures


def schedule(n):
    rng = random.Random(883100 + n)
    seeds = list(range(8100001 + (n - 1) * 10, 8100001 + n * 10))
    order = [0, 1] * 5
    rng.shuffle(seeds)
    rng.shuffle(order)
    return [(s, arm) for s, i in zip(seeds, order) for arm in (("a", "b") if not i else ("b", "a"))]


def describe(rows, overlap=False):
    out = {}
    for metric in ["verify", "exit", "score", "cpu"]:
        before = [x[metric] for x in rows if x["arm"] == "a"]
        after = [x[metric] for x in rows if x["arm"] == "b"]
        d = [x - y for x, y in zip(before, after, strict=True)]
        saving = median(d)
        noise = 1.4826 * median(abs(x - saving) for x in d) * 1.2533 / math.sqrt(len(d))
        out[metric] = dict(
            before=median(before),
            after=median(after),
            saving=saving,
            noise=noise,
            improved=sum(x > 0 for x in d),
            lo=sorted(d)[1],
            hi=sorted(d)[-2],
            max=max(after),
        )
    v = out["verify"]
    out["keep"] = (
        v["before"] > v["after"]
        and v["saving"] > v["noise"]
        and (not overlap or out["exit"]["after"] <= out["exit"]["before"])
    )
    return out


def paired(root, n, previous, folder, overlap=False):
    (folder / "pairs").mkdir(exist_ok=False)
    exes = {"a": binary(root, previous), "b": binary(root, n)}
    rows = []
    for seed, arm in schedule(n):
        dest = folder / "pairs" / f"{seed}-{arm}"
        try:
            with dest.with_suffix(".log").open("x") as f, contextlib.redirect_stdout(f):
                train(exes[arm], seed, dest)
            result = read(dest / "result.json")
            a, b, c = result["ticks"]
            row = dict(
                seed=seed,
                arm=arm,
                exit=(b - a) / 1e6,
                score=(c - a) / 1e6,
                verify=(c - b) / 1e6,
                cpu=result["cpu_seconds"] * 1e3,
                points=result["score"],
                decisions=result["decisions"],
                policy=sha(dest / "net.mpw"),
                episodes=sha(dest / "episodes.csv.gz"),
            )
        except Exception:
            row = dict(seed=seed, arm=arm, error=traceback.format_exc())
        print(row, flush=True)
        rows.append(row)
        dump(folder / "paired.json", rows)
    require(len(rows) == 20 and all("error" not in r for r in rows), "failed launch")
    for left, right in zip(rows[::2], rows[1::2]):
        require(
            all(left[k] == right[k] for k in ("seed", "policy", "episodes", "points", "decisions")),
            "paired outcomes differ",
        )
    summary = describe(rows, overlap)
    dump(folder / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def run_trial(root, n, previous, overlap):
    folder = root / f"t{n}"
    require(not (folder / "plan.json").exists(), "trial exists")
    conf = dict(
        number=n,
        previous=previous,
        overlap=overlap,
        reference=sha(ORIGINAL),
        jobs=schedule(n),
        binaries={str(k): sha(binary(root, k)) for k in (n, previous)},
        cpu_sources={f.name: sha(f) for f in sorted(HERE.iterdir()) if f.is_file()},
        trainer=sha(ROOT / "metalpuffer"),
        seed_offset=7000000,
    )
    dump(folder / "plan.json", conf)
    failures = check_corpus(root, n, folder / "corpus")
    if failures:
        dump(folder / "summary.json", dict(keep=False, failures=failures))
        raise ValueError("rejected on identity")
    paired(root, n, previous, folder, overlap)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("number", type=int)
    p.add_argument("previous", type=int)
    p.add_argument("--overlap", action="store_true")
    opts = p.parse_args()
    run_trial(opts.work.resolve(), opts.number, opts.previous, opts.overlap)
