"""Work-conserving schedule for the same CPU program, stream IDs and groups."""

import os
import signal
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
H2H = HERE.parent / "head_to_head"
sys.path.insert(0, str(H2H))
import evaluate
from common import ROOT, require

original = evaluate.sharded


def scheduled(spec, seed, n, hidden, layers, tmp):
    require(n % 4 == 0, "must use groups of four")
    cmd = [
        HERE / "build/queue",
        "0",
        str(evaluate.WORKERS),
        str(n),
        tmp,
        spec,
        str(seed),
        str(hidden),
        str(layers),
    ]
    with subprocess.Popen(cmd, cwd=ROOT, start_new_session=True, stdout=subprocess.PIPE) as child:
        try:
            data, _ = child.communicate(timeout=1500)
        except BaseException:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
            raise
        require(child.returncode == 0 and len(data.splitlines()) == n // 4, "incomplete CPU worker")
    rows = []
    for i in range(0, n, 4):
        with (tmp / f"{i}.csv").open() as f:
            group = evaluate.parse(f, i)
        require(sorted(r[0] for r in group) == list(range(i, i + 4)), "invalid lanes")
        rows.extend(group)
    return sorted(rows)


def select(workers=4, dynamic=False):
    evaluate.WORKERS = workers
    evaluate.sharded = scheduled if dynamic else original
