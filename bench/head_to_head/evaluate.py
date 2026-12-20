#!/usr/bin/env python3
"""Apply the same pinned CPU scorer to an exported policy from either trainer."""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gzip
import io
import json
import statistics
import struct
import subprocess
import tempfile
import time
from pathlib import Path

from common import BUILD, ROOT, XP, require, sha

COLUMNS = ["env", "episode", "score", "frames", "steps", "truncated"]
WORKERS = 4
MAX_STEPS = 36000


def encode(rows):
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows(rows)
    return output.getvalue().encode()


def parse(stream, offset=0):
    rows = csv.reader(stream)
    require(next(rows) == COLUMNS, "unexpected evaluator CSV")
    return [(int(e) + offset, int(i), int(s), int(f), int(t), int(z)) for e, i, s, f, t, z in rows]


def summarize(rows, n):
    require(len(rows) == n and [r[0] for r in rows] == list(range(n)), "missing or duplicate episode")
    for _, i, s, f, t, z in rows:
        require(i == 0 and 0 <= s <= 864 and 1 <= t <= MAX_STEPS, "invalid episode")
        require(3*t-2 <= f <= 3*t and z in (0, 1) and (not z or t == MAX_STEPS), "invalid boundary")
    scores = [r[2] for r in rows]
    return dict(episodes=n, truncated=sum(r[5] for r in rows), score=sum(scores)/n,
                score_sd=statistics.stdev(scores), minimum=min(scores), maximum=max(scores),
                max_score_episodes=scores.count(864), decisions=sum(r[4] for r in rows),
                frames=sum(r[3] for r in rows))


def original(spec, seed, n, hidden, layers, tmp):
    csv_file = tmp / "reference.csv"
    cmd = [XP / "build/breakout_eval", "--policy", spec, "--envs", str(n),
           "--episodes-per-env", "1", "--seed", str(seed), "--max-steps", str(MAX_STEPS),
           "--puffer-hidden", str(hidden), "--puffer-layers", str(layers), "--episodes-csv", csv_file]
    val = json.loads(subprocess.check_output(cmd, cwd=ROOT, timeout=1800))
    with csv_file.open() as f:
        rows = sorted(parse(f))
    require(abs(val["score_mean"] - summarize(rows, n)["score"]) < 1e-6, "CPU summary differs from CSV")
    return rows


def sharded(spec, seed, n, hidden, layers, tmp):
    require(n % 4 == 0, "sharding requires a multiple of four")
    workers = min(WORKERS, n//4)

    def execute(w):
        cmd = [BUILD / "shard", str(w), str(workers), str(n), tmp, spec, str(seed), str(hidden), str(layers)]
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, timeout=1500)
        if result.returncode:
            raise RuntimeError(f"CPU worker {w} failed {result.returncode} " +
                               result.stderr.decode(errors="replace")[-300:])
        require(len(result.stdout.splitlines()) == len(range(4*w, n, 4*workers)), "missing group")
        rows = []
        for i in range(4*w, n, 4*workers):
            with (tmp / f"{i}.csv").open() as f:
                group = parse(f, i)
            require(sorted(r[0] for r in group) == list(range(i, i+4)), "invalid group")
            rows.extend(group)
        return rows

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        return sorted(row for part in pool.map(execute, range(workers)) for row in part)


def convert_matched(mpw, hidden, layers):
    """Repack a zero-bias linear-encoder MinGRU to upstream tensor order, losslessly."""
    data = mpw.read_bytes()
    hdr = struct.unpack_from("<32I", data)
    require(hdr[0:5] == (0x3157504D, 5, 118, hidden, layers), "unexpected network shape")
    require(hdr[5:8] == (0, 1, 3) and hdr[15] == 3 and not any(hdr[16:23])
            and hdr[23:25] == (1, 1) and not any(hdr[25:]), "unexpected policy extras")
    pos = 128

    def read_matrix(rows, cols):
        nonlocal pos
        end = pos+rows*cols*4
        matrix = data[pos:end]
        pos = end+rows*4
        bias = struct.unpack(f"<{rows}f", data[end:pos])
        require(all(x == 0 for x in bias), "matched policy has nonzero biases")
        return matrix

    enc = read_matrix(hidden, 118)
    blocks = []
    a = 4*hidden**2
    for _ in range(layers):
        block = read_matrix(hidden*3, hidden)
        # MP stores update gate, candidate, highway. Upstream swaps the first two.
        blocks.append(block[a:2*a] + block[:a] + block[2*a:])
    decoder = read_matrix(3, hidden) + read_matrix(1, hidden)
    require(pos == len(data), "trailing weights")
    return enc + decoder + b"".join(blocks)


def score(spec, seed, n, hidden=32, layers=4, output=None, crosscheck=False):
    t = time.monotonic()
    if spec != "uniform":
        kind, file = spec.split(":", 1)
        require(kind in ("mpw", "puffer"), "invalid checkpoint type")
        spec = f"{kind}:{Path(file).resolve()}"
    with tempfile.TemporaryDirectory(prefix="h2h-eval-") as tmp:
        rows = sharded(spec, seed, n, hidden, layers, Path(tmp))
        result = summarize(rows, n)
        result.update(seed=seed, cpu_seconds=time.monotonic()-t, hidden=hidden, layers=layers)
        if crosscheck:
            baseline = original(spec, seed, n, hidden, layers, Path(tmp))
            require(rows == baseline, "episode-level mismatch vs unmodified evaluator")
            result.update(original_identical=True)
    if output:
        output.parent.mkdir(exist_ok=True, parents=True)
        output.write_bytes(gzip.compress(encode(rows), mtime=0))
        result["episode_sha256"] = sha(output)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", required=True, help="mpw:FILE, puffer:FILE or uniform")
    p.add_argument("--episodes", type=int, default=1024)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--out", type=Path)
    p.add_argument("--crosscheck", action="store_true")
    opts = p.parse_args()
    print(json.dumps(score(opts.policy, opts.seed, opts.episodes, opts.hidden, opts.layers,
                           opts.out, opts.crosscheck), indent=2))
