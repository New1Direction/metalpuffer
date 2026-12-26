"""Independent reanalysis of the ten earlier first/second process pairs.

These are historical releases. No invocation in this file can access a live
campaign journal or satisfy its requirement for new, independent rebuilds.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from .archive import STUDY, from_git
from .bench import original_command
from .common import REPO, digest, require, seal, sha, strict_loads
from .recipes import BASE
from .report import export_table
from .validate import FILES, OFFSET, audit_games, check_output, reconcile


def historical_cold(dest):
    dest = Path(dest).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=False)
    hashes = strict_loads(from_git("first_launch/data/hashes.json"))
    rows = []
    executables = None
    for seed in range(264001, 264011):
        data = from_git(f"first_launch/data/{seed}.zip")
        require(digest(data) == hashes[str(seed)], "historical cold archive hash")
        with ZipFile(BytesIO(data)) as archive:
            meta = strict_loads(archive.read("build.json"))
            require(
                meta["seed"] == seed
                and meta["probe"] is False
                and len(meta["builds"]) == 3
                and all(build["rc"] == 0 for build in meta["builds"]),
                "wrong cohort or incomplete builds",
            )
            if not executables:
                executables = meta["binaries"]
            require(meta["binaries"] == executables, "different production binaries")
            for key in (
                "examples/puffer_breakout.metal",
                "src/ppo.mm",
                "runtime/puffernet.h",
                "bench/learning/queue.c",
                "bench/head_to_head/evaluate.py",
            ):
                require(meta["sources"][key] == sha(REPO / key), "production source differs from the pin")
            record = dict(
                seed=seed,
                archive_sha256=digest(data),
                source_commit=meta["commit"],
                build_ms=sum(r["elapsed_ns"] for r in meta["builds"]) / 1e6,
            )
            match = None
            for label in ("first", "second"):
                out = dest / str(seed) / label
                for name in (*FILES, "replay.csv.gz"):
                    seal(out / name, archive.read(label + "/" + name))
                args = original_command(REPO, Path("$ROOT"), seed, Path("$ROOT") / label, BASE)
                meta_result = strict_loads(archive.read(label + "/result.json"))
                a, b, c = meta_result["ticks"]
                require(0 < a < b < c, "recorded clock order")
                result = check_output(out, seed, args, (a, c))
                replay = strict_loads(archive.read(label + "-replay.log"))
                require(
                    replay["seed"] == seed + OFFSET
                    and sha(out / "replay.csv.gz") == replay["episode_sha256"],
                    "archived replay seed or episode hash",
                )
                reconcile(audit_games(out / "episodes.csv.gz", out / "replay.csv.gz"), replay)
                identity = {k: result[k] for k in ("games", "policy", "score", "decisions", "truncated")}
                if match is not None:
                    require(match == identity, "repeated release did not reproduce")
                match = identity
                for key in ("wall_ms", "engine_ms", "exit_ms", "eval_ms", "overhead_ms"):
                    record[label + "_" + key] = result[key]
            rows.append(
                record
                | match
                | dict(first_minus_second_ms=record["first_wall_ms"] - record["second_wall_ms"])
            )
    report = dict(
        kind="previous first and second releases only",
        eligible=False,
        source=STUDY,
        archives=len(rows),
        games=2048 * len(rows),
        binaries=executables,
        prior_source_commit=rows[0]["source_commit"],
        medians={k: median(r[k] for r in rows) for k in rows[0] if k.endswith("_ms")},
        identical_pairs=len(rows),
        minimum_score=min(r["score"] for r in rows),
        first_under_1000=sum(r["first_wall_ms"] < 1000 for r in rows),
        second_under_1000=sum(r["second_wall_ms"] < 1000 for r in rows),
    )
    export_table(dest / "archived-first-second.csv", rows)
    seal(dest / "archived-first-second.json", report)
    return report
