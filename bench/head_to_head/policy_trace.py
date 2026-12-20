"""Read logits and recurrent states from the actual native inference path."""

from __future__ import annotations

import gzip
import math
import os
import struct
import subprocess
import tempfile
from pathlib import Path

from common import BUILD, CONFIG, ROOT, require, sha
from design import P, mode

SPEC = P["inference"]


def compare(cpu, gpu, layers, precision, max_input):
    n = SPEC["lanes"]
    size = n * layers * 32
    shape = struct.Struct(f"<{n * 3}f{size}f{2 * n}i")
    require(len(cpu) == len(gpu) == SPEC["steps"] * shape.size, "incomplete trace")
    errors = {k: [0.0] * 4 for k in ("logits", "hidden")}
    different = {"greedy": 0, "sampled": 0}
    tv = 0.0

    def softmax(x):
        w = [math.exp(v - max(x)) for v in x]
        return [v / sum(w) for v in w]

    for step, (a, b) in enumerate(
        zip(shape.iter_unpack(cpu), shape.iter_unpack(gpu), strict=True)
    ):
        for label, start, end in (
            ("logits", 0, n * 3),
            ("hidden", n * 3, n * 3 + size),
        ):
            for x, y in zip(a[start:end], b[start:end]):
                require(
                    math.isfinite(x) and math.isfinite(y),
                    f"nonfinite {label} at {step}",
                )
                delta = abs(x - y)
                e = errors[label]
                e[0] += delta**2
                e[1] += x * x
                e[2] = max(e[2], delta)
                e[3] += 1
        for i in range(n):
            x = softmax(a[3 * i : 3 * i + 3])
            y = softmax(b[3 * i : 3 * i + 3])
            tv += sum(abs(u - v) for u, v in zip(x, y)) / 2
            for label, k in (("greedy", -2 * n + i), ("sampled", -n + i)):
                require(a[k] in (0, 1, 2) and b[k] in (0, 1, 2), "illegal action")
                different[label] += a[k] != b[k]
    count = n * SPEC["steps"]
    tol = SPEC[precision]
    vals = {
        k: {
            "n": int(e[3]),
            "max_abs": e[2],
            "relative_rms": math.sqrt(e[0] / max(e[1], e[3])),
        }
        for k, e in errors.items()
    }
    ok = (
        all(e["relative_rms"] <= tol["relative_rms"] for e in vals.values())
        and tv / count <= tol["mean_tv"]
        and min(1 - d / count for d in different.values()) >= tol["min_agreement"]
        and max_input <= (2**-25 if precision == "fp16" else 0)
    )
    return {
        "pass": ok,
        **vals,
        "decisions": count,
        "different": different,
        "mean_tv": tv / count,
        "preprocessing_max_abs": max_input,
        "precision": precision,
    }


def inputs():
    file = CONFIG / "inference.gz"
    if not file.exists():
        tmp = BUILD / "batch.dat"
        subprocess.run([BUILD / "trace_cpu", tmp], cwd=ROOT, check=True)
        file.write_bytes(gzip.compress(tmp.read_bytes(), mtime=0))
    return file


def inspect(j, checkpoint, policy, kind):
    layers = j["config"]["layers"]
    prec = j["config"]["precision"]
    with tempfile.TemporaryDirectory() as folder:
        inp, cpu, gpu = [Path(folder) / f for f in ("in", "cpu", "gpu")]
        inp.write_bytes(gzip.decompress(inputs().read_bytes()))
        subprocess.run(
            [BUILD / "trace_cpu", inp, cpu, str(layers), kind, policy],
            check=True,
            cwd=ROOT,
        )
        if j["backend"] == "metal":
            cmd = [BUILD / "trace_metal", inp, gpu, str(layers), prec, checkpoint]
            cwd = BUILD / mode(j) / "trace"
            env = dict(os.environ, MP_NO_PSO_CACHE="1")
        else:
            cmd = [
                BUILD / "cuda" / ("trace_" + mode(j)),
                inp,
                gpu,
                str(layers),
                checkpoint,
            ]
            cwd = BUILD / "cuda"
            env = os.environ.copy()
        result = subprocess.run(
            cmd,
            check=True,
            cwd=cwd,
            capture_output=True,
            env=env,
            timeout=240,
            text=True,
        )
        line = next(s for s in result.stdout.splitlines() if s.startswith("inputs "))
        _, rounded, max_diff = line.split()
        stats = compare(
            cpu.read_bytes(), gpu.read_bytes(), layers, prec, float(max_diff)
        )
        return dict(
            stats,
            rounded=int(rounded),
            cpu=sha(cpu),
            native=sha(gpu),
            batch=sha(inp),
            exported=sha(policy),
            checkpoint=sha(checkpoint),
        )


if __name__ == "__main__":
    print(sha(inputs()))
