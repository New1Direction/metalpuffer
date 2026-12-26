"""Read pinned historical data without restoring the large research branch.

This is a data audit, never a fresh training launch or evidence of a speedup.
"""

from __future__ import annotations

import csv
import gzip
import io
import statistics
from pathlib import Path
from zipfile import ZipFile

from .common import PIN, REPO, digest, git, require, seal, sha, strict_loads
from .validate import OFFSET, audit_games, episodes, metrics, policy, reconcile

STUDY = "1152c7c2b2dc8c345a9c324f2cfcad61ee863277"
PREFIX = "bench/learning/"


def from_git(name):
    return git(REPO, "show", f"{STUDY}:{PREFIX}{name}", binary=True)


def unpack_one(out, row, *, target=None, create=True):
    from .bench import original_command
    from .recipes import BASE

    seed = int(row["seed"])
    require(
        (row["phase"], row["arm"])
        in (("axis_pairs", "prior"), ("axis_pairs", "p3v2"), ("axis_consecutive", "p3v2")),
        "unknown historical recipe",
    )
    long = row["arm"] == "prior"
    rollouts = 213 if long else 172
    budget = rollouts * 16384
    runroot = Path("$REPO/bench/learning/build/release")
    config = original_command(REPO, runroot, seed, Path("$RUN"), BASE)
    args = config["argv"]
    if long:
        args[args.index("--total-steps") + 1] = str(budget)
        args[args.index("--muon-input-gains") + 1] = "4x8,2x128,4x1,108x0.25"
    gains = args[args.index("--muon-input-gains") + 1]
    require(
        int(row["budget_steps"]) == budget
        and int(row["updates"]) == rollouts * 4
        and int(row["eval_seed"]) == seed + OFFSET
        and int(row["episodes"]) == 1024
        and row["complete"] == "1"
        and row["nonfinite"] == "0",
        "different release record",
    )
    blob = from_git(row["archive"])
    target = out / str(seed) if target is None else target
    if create:
        target.mkdir(parents=True, exist_ok=False)
    with ZipFile(io.BytesIO(blob)) as z:
        r = strict_loads(z.read("run.json"))
        j = r["job"]
        require(r["complete"] is True and r["nonfinite"] is False and r["returncode"] == 0, "study failure")
        require(
            r["command"] == args
            and r["cwd"] == str(runroot)
            and b"NaNs=NO" in z.read("process.log")
            and j["backend"] == "metal"
            and j["build"] == "release"
            and j["phase"] == row["phase"]
            and j["arm"] == row["arm"]
            and j["id"] == row["id"]
            and j["extra"] == ["--muon-input-gains", gains]
            and j["batch"] == 16384
            and j["seed"] == seed
            and j["eval_seed"] == seed + OFFSET
            and j["updates"] == rollouts * 4
            and j["updates_per_rollout"] == 4
            and j["decay"] == rollouts
            and j["budgets"] == [budget]
            and j["steps"] == budget
            and j["workers"] == 10
            and j["dynamic"] is True,
            "study training contract",
        )
        require(
            r["environment"] == {"MP_NO_PSO_CACHE": "1", "MP_CPU_SHARE": "0", "MP_ROLLOUT_PATH": "mega"},
            "unexpected training configuration",
        )
        logs = gzip.decompress(z.read("train.jsonl.gz"))
        train = metrics([strict_loads(line) for line in logs.splitlines()], rollouts=rollouts)
        evidence = z.read("evidence.zip")
        require(digest(evidence) == r["archive_sha256"], "corrupt archive")
        with ZipFile(io.BytesIO(evidence)) as files:
            for label, entry in (("net.mpw", f"{budget}.mpw"), ("episodes.csv.gz", f"{budget}.csv.gz")):
                data = files.read(entry)
                if create:
                    seal(target / label, data)
                require((target / label).read_bytes() == data, "archived policy or ordered file changed")
            ck = digest(files.read("native.ck"))
    (record,) = r["checkpoints"]
    require(
        record["seed"] == seed + OFFSET and record["steps"] == budget and ck == record["native_sha256"],
        "checkpoint",
    )
    mpw = policy(target / "net.mpw")
    require(mpw == row["mpw_sha256"] == record["sha256"], "archived MPW")
    require(sha(target / "episodes.csv.gz") == record["episode_sha256"], "archived episodes")
    stats = episodes(target / "episodes.csv.gz")
    reconcile(stats, record)
    a, b, c = r["launch_ns"], r["exit_ns"], record["verified_ns"]
    require(
        a < b < c
        and (b - a) / 1e9 == float(row["process_s"])
        and (c - a) / 1e9 == float(row["startup_to_verified_s"])
        and (c - b) / 1e9 == float(row["evaluation_s"])
        and train["engine_ms"] == float(row["native_log_s"]) * 1000 == r["engine_s"] * 1000
        and train["sps"] == float(row["sps"]) == r["sps"]
        and stats["truncated"] == int(row["truncated"])
        and record["evaluation_s"] == float(row["evaluation_s"])
        and 0 < record["cpu_seconds"] <= record["evaluation_s"]
        and stats["score"] == float(row["raw_score"]),
        "raw timing or score differs from table",
    )
    return dict(
        seed=seed,
        **train,
        **stats,
        policy=mpw,
        archive=digest(blob),
        wall_ms=(c - a) / 1e6,
        exit_ms=(b - a) / 1e6,
        eval_ms=(c - b) / 1e6,
        source=row["archive"],
    )


def audit(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    data = git(REPO, "show", f"{PIN}:{PREFIX}heldout.csv", binary=True)
    rows = [
        r
        for r in csv.DictReader(io.StringIO(data.decode()))
        if r["phase"] == "axis_pairs" and r["arm"] == "p3v2"
    ]
    require(sorted(int(r["seed"]) for r in rows) == list(range(263201, 263231)), "incomplete table")
    results = [unpack_one(out, r) for r in rows]
    demo = out / "42"
    demo.mkdir()
    with ZipFile(io.BytesIO(from_git("tests/readme42.zip"))) as z:
        for name in ("net.mpw", "episodes.csv.gz", "result.json", "replayed.csv.gz", "train.jsonl"):
            seal(demo / name, z.read("short/" + name))
    sample = audit_games(demo / "episodes.csv.gz", demo / "replayed.csv.gz")
    result = strict_loads((demo / "result.json").read_bytes())
    reconcile(sample, result)
    require(
        policy(demo / "net.mpw") == result["mpw_sha256"] and result["seed"] == 7000042,
        "example network or seed differs",
    )
    stats = {
        key: statistics.median(r[key] for r in results)
        for key in ("engine_ms", "exit_ms", "eval_ms", "wall_ms", "decisions")
    }
    stats.update(
        mean_points=statistics.fmean(r["score"] for r in results),
        passed=sum(r["score"] >= 700 for r in results),
        episodes=sum(r["episodes"] for r in results),
        launches=len(results),
    )
    seal(
        out / "historical.json",
        dict(
            kind="archive audit only",
            revision=STUDY,
            release=PIN,
            table=digest(data),
            aggregate=stats,
            rows=results,
            example=sample,
        ),
    )
    return stats
