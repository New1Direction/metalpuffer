"""Isolated child. Reuse the frozen run_one.run verbatim, including both monotonic endpoints.

No work is done on weights or games until the original parent invokes it.
All novel scoring paths still pass through evaluate.summarize/encode/sha.
"""

from __future__ import annotations

import argparse
import json
import resource
import struct
import subprocess
import sys
import time
from pathlib import Path


def configure(reference, trainer, scorer, cfg):
    from .common import require
    from .recipes import recipe

    sys.path[:0] = [str(reference / name) for name in ("bench/learning", "bench/head_to_head")]
    import evaluate
    import queue_eval
    import run_one

    require(Path(run_one.__file__).resolve().is_relative_to(reference), "wrong launcher")
    require(
        Path(evaluate.__file__).resolve() == reference / "bench/head_to_head/evaluate.py", "wrong evaluator"
    )
    require(
        Path(queue_eval.__file__).resolve() == reference / "bench/learning/queue_eval.py", "wrong queue"
    )
    require(run_one.evaluate is evaluate is queue_eval.evaluate, "inconsistent evaluator modules")
    run_one.ROOT = trainer
    command = run_one.command
    choose = queue_eval.select

    def configure_command(name, seed, folder):
        args, runtime, _ = command(name, seed, folder)
        return recipe(args, runtime, cfg)

    def packed(spec, seed, n, hidden, layers, tmp):
        require((n, hidden, layers) == (1024, 32, 1), "wrong evaluation task")
        out = subprocess.run(
            [scorer, spec, str(seed), str(cfg["workers"])],
            cwd=reference,
            stdout=subprocess.PIPE,
            timeout=120,
            check=True,
        ).stdout
        row = struct.Struct("<5i")
        require(len(out) == n * row.size, "incomplete scorer")
        return [(i, 0, score, frames, steps, z) for i, score, frames, steps, z in row.iter_unpack(out)]

    def select(workers, dynamic):
        require(dynamic and workers == 10, "unexpected launcher change")
        choose(cfg["workers"], True)

    run_one.command = configure_command
    run_one.ROLLOUTS["gpu-short"] = cfg["rollouts"]
    if cfg["scorer"] == "packed":
        from .quarantine import admissible

        require(scorer and scorer.is_file(), "no packed scorer")
        admissible(scorer)
        queue_eval.scheduled = packed
    run_one.select = select
    return run_one, evaluate


def child():
    from .common import read, require

    p = argparse.ArgumentParser()
    p.add_argument("spec", type=Path)
    a = p.parse_args()
    spec = read(a.spec)
    data = Path(spec["folder"]).resolve()
    require(not data.exists(), "stale launch")
    ref = Path(spec["reference"]).resolve()
    trainer = Path(spec["trainer"]).resolve()
    scorer = Path(spec["scorer_path"]).resolve() if spec.get("scorer_path") else None
    run_one, evaluate = configure(ref, trainer, scorer, spec["config"])
    seed = spec["seed"]
    if "archived_policy" in spec:
        run_one.select(10, True)
        start = time.monotonic_ns()
        result = evaluate.score(
            "mpw:" + spec["archived_policy"], seed + 7000000, 1024, layers=1, hidden=32, output=data
        )
        end = time.monotonic_ns()
        result["archive_eval_ns"] = end - start
        print(json.dumps(result, allow_nan=False))
        return
    run_one.run(seed, data, name="gpu-short")
    # The verified timestamp and original evidence have already been written. These
    # are aggregate child process counters for this launch, without any sampler
    # running alongside the timed native workload.
    from .common import seal

    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    seal(
        data / "usage.json",
        dict(
            peak_child_rss_bytes=r.ru_maxrss,
            child_user_seconds=r.ru_utime,
            child_system_seconds=r.ru_stime,
            voluntary_switches=r.ru_nvcsw,
            involuntary_switches=r.ru_nivcsw,
            energy_j=None,
            scope="trainer and CPU scoring children of one fresh macOS launcher",
        ),
    )


if __name__ == "__main__":
    child()
