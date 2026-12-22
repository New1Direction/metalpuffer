"""Use the unmodified single-process CPU judge as the file-level oracle."""

from __future__ import annotations

import gzip
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "learning"))
import run_one
from common import ROOT, XP, dump, require, sha
import evaluate

N = 1024
OFFSET = 7_000_000
ORIGINAL = XP / "build/breakout_eval"
QUEUE = ROOT / "bench/learning/build/queue"


def reference(spec, seed, out, *, candidate=None):
    """Materialize a separate gzip from the original C evaluator. Never time this as fast work."""
    require(not out.exists(), "refusing to overwrite reference")
    out.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic_ns()
    with tempfile.TemporaryDirectory(prefix="mp-oracle-") as temp:
        rows = evaluate.original(spec, seed, N, 32, 1, Path(temp))
    summary = evaluate.summarize(rows, N)
    out.write_bytes(gzip.compress(evaluate.encode(rows), mtime=0))
    summary.update(
        seed=seed,
        sha256=sha(out),
        elapsed_ns=time.monotonic_ns() - start,
        evaluator=sha(ORIGINAL),
        identical=None if candidate is None else out.read_bytes() == candidate.read_bytes(),
    )
    dump(out.with_suffix(".json"), summary)
    require(summary["identical"] is not False, "original evaluator bytes differ")
    return summary


def cases(base):
    for s in range(265001, 265041):
        yield str(s), "mpw:" + str((base / str(s) / "net.mpw").resolve()), s + OFFSET
    yield "uniform", "uniform", 7_265_041


def weak(base):
    # Same training program and settings, just fewer rollouts, for shorter test cases.
    import os

    for i, seed in enumerate(range(265011, 265041)):
        count = (1, 8, 40, 100, 140)[i // 6]
        folder = (base / str(seed)).resolve()
        folder.mkdir(exist_ok=False)
        args, env, _ = run_one.command("gpu-short", seed, folder)
        args[args.index("--total-steps") + 1] = str(count * 512 * 32)
        env["MP_NO_PSO_CACHE"] = "1"
        opts = {k: v for k, v in os.environ.items() if not k.startswith(("MP_", "H2H_", "STUDY_"))}
        dump(folder / "command.json", dict(argv=args, env=env, weak_rollouts=count))
        with (folder / "process.log").open("x") as log:
            proc = subprocess.run(
                args,
                cwd=ROOT,
                env=dict(opts, **env),
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=600,
            )
        last = (folder / "train.jsonl").read_text().splitlines()
        ok = (
            proc.returncode == 0
            and "NaNs=NO" in (folder / "process.log").read_text()
            and len(last) == count
        )
        dump(
            folder / "weak.json",
            dict(seed=seed, returncode=proc.returncode, rollouts=count, success=ok),
        )
        require(ok, f"failed weak launch {seed}")
        print("weak", seed, count, sha(folder / "net.mpw"), flush=True)


def make_references(base):
    import concurrent.futures

    output = base / "oracle"
    output.mkdir(exist_ok=False)

    def evaluate_one(item):
        name, spec, seed = item
        prior = base / name / "episodes.csv.gz"
        x = reference(
            spec, seed, output / (name + ".csv.gz"), candidate=prior if prior.exists() else None
        )
        print(name, x["score"], x["decisions"], x["truncated"], flush=True)
        return x

    # CPU-only correctness work. No timing trial runs concurrently.
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        records = list(pool.map(evaluate_one, cases(base)))
    require(len(records) == 41 and any(x["truncated"] for x in records), "coverage")
    require(
        len({sha(base / name / "net.mpw") for name, s, seed in cases(base) if name != "uniform"})
        == 40,
        "duplicate weights",
    )
    print("PASS 41 original scores, 40 distinct MPW exports and uniform")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["weak", "references"])
    p.add_argument("baseline", type=Path)
    args = p.parse_args()
    (weak if args.action == "weak" else make_references)(args.baseline.resolve())
