"""Compare one native training rollout with and without timing instrumentation."""

from __future__ import annotations
import argparse
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
from common import BUILD, dump, require, sha
from design import cmd, mode, P, schedule, source_file
from train import clean, upstream


def check(out):
    results = {}
    for j in schedule("cuda", "development"):
        j["steps"] = P["batch"]
        values = []
        rows = []
        for binary in ["stock", "puffer"]:
            with tempfile.TemporaryDirectory() as temp:
                work = Path(temp)
                args, cwd = cmd(j, work)
                args[0] = str(BUILD / "cuda" / (binary + "_" + mode(j)))
                env = dict(os.environ, H2H_BOUNDARIES="1", CUDA_CACHE_DISABLE="1")
                result = subprocess.run(
                    args, cwd=cwd, env=env, capture_output=True, timeout=600, text=True
                )
                require(
                    result.returncode == 0,
                    clean((result.stdout + result.stderr)[-1000:], work),
                )
                resolved = (work / "logs/breakout" / (j["id"] + ".ini")).read_text()
                require(
                    not upstream.resolved_mismatches(args, resolved), "ignored flags"
                )
                policy = source_file(j, work, j["steps"])
                x = [v for (v,) in struct.iter_unpack("<f", policy.read_bytes())]
                require(
                    len(x) == 16192 and all(math.isfinite(v) for v in x),
                    "invalid checkpoint",
                )
                rows.append(
                    {"command": [clean(x, work) for x in args], "sha256": sha(policy)}
                )
                values.append(x)
        delta = [abs(a - b) for a, b in zip(*values, strict=True)]
        results[mode(j)] = dict(
            runs=rows,
            identical=max(delta) == 0,
            max_abs=max(delta),
            mean_abs=sum(delta) / len(delta),
        )
    dump(out, results)
    require(
        all(r["identical"] for r in results.values()),
        "one-update stock control differs, investigate before confirmation",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    check(ap.parse_args().out)
