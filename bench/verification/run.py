#!/usr/bin/env python3
"""Train with the unchanged M4 recipe and score the final export on the CPU."""

from __future__ import annotations

import argparse
from functools import partial
import os
import signal
import struct
import subprocess
from contextlib import contextmanager
from pathlib import Path

from oracle import HERE, N, OFFSET, QUEUE, evaluate, reference, require, run_one
import queue_eval


RECORD = struct.Struct("<5i")


def records(exe, spec, seed, n, hidden, layers, tmp):
    require((n, hidden, layers) == (1024, 32, 1), "use the fixed Breakout protocol")
    # A resumed campaign can still point at a pre-fix worker. Fail closed.
    args = [exe, spec, str(seed), str(evaluate.WORKERS), "--require-frozen"]
    with subprocess.Popen(
        args, cwd=run_one.ROOT, start_new_session=True, stdout=subprocess.PIPE
    ) as child:
        try:
            buf, _ = child.communicate(timeout=1500)
        except BaseException:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
            raise
        require(child.returncode != 2, "scorer rejected the protocol. Rebuild with bench/verification/build.sh")
        require(child.returncode == 0 and len(buf) == n * RECORD.size, "incomplete CPU score")
    return [
        (i, 0, score, frames, steps, capped)
        for i, score, frames, steps, capped in RECORD.iter_unpack(buf)
    ]


@contextmanager
def using(exe):
    # run_one.select() installs the scheduled function in the evaluator.
    # Point its process launcher at the selected build only in this context.
    prev = (queue_eval.HERE, queue_eval.scheduled, evaluate.sharded, evaluate.WORKERS)
    exe = exe.resolve()
    require(exe.is_file(), "build the CPU scorer")
    try:
        if exe.name == "queue":
            require(exe.parent.name == "build", "expected build/queue")
            queue_eval.HERE = exe.parent.parent
        else:
            queue_eval.scheduled = partial(records, exe)
        queue_eval.select(10, True)
        yield
    finally:
        queue_eval.HERE, queue_eval.scheduled, evaluate.sharded, evaluate.WORKERS = prev


def standalone(exe, spec, seed, output):
    require(not output.exists(), "output exists")
    with using(exe):
        return evaluate.score(spec, seed, N, hidden=32, layers=1, output=output)


def check_existing(folder, seed):
    out = folder / "crosscheck"
    out.mkdir(exist_ok=False)
    spec = "mpw:" + str((folder / "net.mpw").resolve())
    measured = folder / "episodes.csv.gz"
    original = reference(spec, seed + OFFSET, out / "original.csv.gz", candidate=measured)
    legacy = out / "queue.csv.gz"
    standalone(QUEUE, spec, seed + OFFSET, legacy)
    require(legacy.read_bytes() == measured.read_bytes(), "different legacy queue episodes")
    print("PASS", seed, "original and legacy queue", original["sha256"])


def train(exe, seed, out):
    with using(exe):
        run_one.run(seed, out, name="gpu-short")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--legacy", action="store_true")
    p.add_argument(
        "--crosscheck",
        action="store_true",
        help="After timing, compare with the unsplit evaluator and original queue.",
    )
    p.add_argument(
        "--existing",
        action="store_true",
        help="Check a saved result without launching training again.",
    )
    args = p.parse_args()
    if args.existing and not args.crosscheck:
        p.error("--existing needs --crosscheck")
    if not args.existing:
        train(QUEUE if args.legacy else HERE / "build/verify", args.seed, args.out)
    if args.crosscheck:
        check_existing(args.out, args.seed)
