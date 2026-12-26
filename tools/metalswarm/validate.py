"""Independent checks of the original launcher outputs and the CPU episode contract."""

from __future__ import annotations

import csv
import gzip
import io
import math
import statistics
import struct
from pathlib import Path

from .common import CONTRACT, digest, finite, read, require, sha, strict_loads

RULE = CONTRACT["trial"]
N = RULE["episodes"]
OFFSET = RULE["evaluation_offset"]
FILES = ("command.json", "net.mpw", "ck", "process.log", "result.json", "train.jsonl", "episodes.csv.gz")
LOG_METRICS = (
    "iter",
    "steps",
    "elapsed_s",
    "sps",
    "trained_sps",
    "rollout_ms",
    "gae_ms",
    "train_ms",
    "sync_ms",
    "ep_return",
    "ep_len",
    "pg_loss",
    "vf_loss",
    "entropy",
    "kl",
    "clipfrac",
    "grad_norm",
    "lr",
)


def episode_bytes(file):
    with gzip.open(file, "rb") as stream:
        data = stream.read(1024 * 1024)
    require(len(data) < 1024 * 1024 and len(data.splitlines()) == N + 1, "missing or extra episode")
    return data


def episodes(file):
    raw = episode_bytes(file)
    rows = csv.reader(io.StringIO(raw.decode("ascii")), strict=True)
    require(next(rows) == RULE["columns"], "episode header")
    scores, frames, decisions, truncated = [], 0, 0, 0
    for expected, row in enumerate(rows):
        require(len(row) == 6 and all(x.isdecimal() for x in row), "bad episode fields")
        lane, episode, score, f, t, z = map(int, row)
        require(lane == expected and episode == 0 and lane < N, "missing, reordered or duplicate lane")
        require(0 <= score <= 864 and 1 <= t <= 36000 and 3 * t - 2 <= f <= 3 * t, "impossible episode")
        require(z in (0, 1) and (not z or t == 36000), "bad truncation")
        frames += f
        decisions += t
        truncated += z
        scores.append(score)
    require(len(scores) == N, "missing games")
    return dict(
        episodes=N,
        score=sum(scores) / N,
        frames=frames,
        decisions=decisions,
        truncated=truncated,
        minimum=min(scores),
        maximum=max(scores),
        max_score_episodes=scores.count(864),
        score_sd=statistics.stdev(scores),
        games=digest(raw),
    )


def audit_games(candidate, reference):
    a, b = episode_bytes(candidate), episode_bytes(reference)
    require(a == b, "ordered reference episodes differ")
    return episodes(reference)


def policy(file):
    raw = Path(file).read_bytes()
    require(len(raw) == 28560, "different MPW length")
    hdr = struct.unpack_from("<32I", raw)
    require(
        hdr
        == (
            0x3157504D,
            5,
            118,
            32,
            1,
            0,
            1,
            3,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            3,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            1,
            1,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ),
        "unexpected MPW network",
    )
    require(all(math.isfinite(x) for (x,) in struct.iter_unpack("<f", raw[128:])), "nonfinite weight")
    return digest(raw)


def metrics(rows, rollouts=172, batch=16384):
    require(len(rows) == rollouts, "training length")
    prev_upper = 0.0
    for i, r in enumerate(rows, 1):
        require(all(k in r for k in LOG_METRICS), "missing training metrics")
        for k, value in r.items():
            finite(value, k)
        require(r["iter"] == i and r["steps"] == i * batch, "out-of-order training")
        # src/ppo.mm reports elapsed_s to 4 decimals and steps/elapsed_s to
        # 1 decimal. A pair of genuine completions can round to the same time.
        # Intersect those rounding intervals and require strictly ordered,
        # disjoint times. Parent monotonic_ns ticks are always exact.
        t, rate = r["elapsed_s"], r["sps"]
        require(t > 0 and rate > 0.05, "bad training clock")
        lo = max(t - 0.0000500001, r["steps"] / (rate + 0.0500001))
        hi = min(t + 0.0000500001, r["steps"] / (rate - 0.0500001))
        require(lo <= hi and lo > prev_upper, "inconsistent training clock or throughput")
        prev_upper = hi
    last = rows[-1]
    return dict(
        engine_ms=last["elapsed_s"] * 1000,
        sps=last["sps"],
        steps=last["steps"],
        **{k: math.fsum(r[k] for r in rows) for k in ("rollout_ms", "train_ms", "sync_ms", "gae_ms")},
    )


def training(file, rollouts=172, batch=16384):
    return metrics([strict_loads(line) for line in Path(file).read_bytes().splitlines()], rollouts, batch)


def reconcile(summary, recorded):
    for k, v in summary.items():
        if k == "games":
            continue
        require(k in recorded and finite(recorded[k], k) == v, f"episode summary differs for {k}")


def freshness(folder, started_ns):
    folder = Path(folder)
    require(not folder.is_symlink() and folder.is_dir(), "missing trial folder")
    for name in FILES:
        f = folder / name
        require(f.is_file() and not f.is_symlink(), f"missing {name}")
        st = f.stat()
        require(st.st_nlink == 1 and st.st_size > 0, f"linked or empty {name}")
        require(
            st.st_mtime_ns >= started_ns and getattr(st, "st_birthtime_ns", st.st_ctime_ns) >= started_ns,
            f"stale output {name}",
        )


def seed_check(cmd, result, seed):
    require(
        type(seed) is int
        and 0 <= seed < 2**63 - OFFSET
        and cmd["MP_NO_PSO_CACHE"] == 1
        and cmd["eval_seed"] == seed + OFFSET
        and result["training_seed"] == seed
        and result["seed"] == seed + OFFSET,
        "different seed or cache",
    )


def validate_trial(folder, seed, expected_command, start_ns, window, rollouts=172, batch=16384):
    """Call only with a newly created trial in a supervisor-assigned directory."""
    folder = Path(folder)
    freshness(folder, start_ns)
    return check_output(folder, seed, expected_command, window, rollouts, batch)


def check_output(folder, seed, expected_command, window, rollouts=172, batch=16384):
    """Reconcile recorded bytes and clocks. Only validate_trial enforces live freshness."""
    cmd, result = read(folder / "command.json"), read(folder / "result.json")
    require(cmd == expected_command, "different command or runtime")
    seed_check(cmd, result, seed)
    require(result["hidden"] == 32 and result["layers"] == 1, "network dimensions")
    require("NaNs=NO" in (folder / "process.log").read_text(), "no finite training marker")
    for k, value in result.items():
        if isinstance(value, (float, int)):
            finite(value, k)
    stats = training(folder / "train.jsonl", rollouts, batch)
    require(
        (result["engine_s"] * 1000, result["sps"], result["steps"])
        == (stats["engine_ms"], stats["sps"], stats["steps"]),
        "logged metrics differ",
    )
    a, b, c = result["ticks"]
    require(
        all(type(v) is int for v in (a, b, c)) and window[0] <= a < b < c <= window[1],
        "stale or invalid monotonic clock",
    )
    require(
        result["launch_to_exit_s"] == (b - a) / 1e9 and result["launch_to_score_s"] == (c - a) / 1e9,
        "wall clocks differ",
    )
    require(
        0 < result["cpu_seconds"] <= (c - b) / 1e9 and stats["engine_ms"] <= (b - a) / 1e6 + 0.05,
        "negative or hidden timing",
    )
    stats.update(
        exit_ms=(b - a) / 1e6,
        eval_ms=(c - b) / 1e6,
        wall_ms=(c - a) / 1e6,
        overhead_ms=(b - a) / 1e6 - stats["engine_ms"],
        policy=policy(folder / "net.mpw"),
    )
    require(
        stats["policy"] == result["mpw_sha256"]
        and sha(folder / "episodes.csv.gz") == result["episode_sha256"],
        "export or game hash mismatch",
    )
    game = episodes(folder / "episodes.csv.gz")
    reconcile(game, result)
    stats.update(game)
    stats.update(
        seed=seed,
        eval_seed=seed + OFFSET,
        score_per_million_steps=stats["score"] * 1e6 / stats["steps"],
        hashes={k: sha(folder / k) for k in FILES},
    )
    return stats
