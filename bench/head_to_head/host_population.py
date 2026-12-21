"""Numerical effects of CPU portability on complete, previously scored finals."""

import argparse
import gzip
import io
import json
from pathlib import Path

from common import HERE, require, read, sha, dump
from cuda_control import load_math
from evidence import digest
from evaluate import parse, summarize
from host_scores import SCORES, probes


def previous(folder, arm, mode):
    content = (folder / "linux.txt").read_text()
    rows = content.split("POLICY " + arm + " ")[1].split("RUN " + mode + "\n")[1]
    return sorted(parse(io.StringIO("\n".join(rows.splitlines()[1:34]))))


def population(folder):
    full = (folder / "population.txt").read_text()
    head, end, _ = full.split("BEGIN-POPULATION\n")[1].partition("END-POPULATION\n")
    require(end, "incomplete population report")
    it = iter(head.splitlines())

    def checksum(name, expected):
        require(next(it).split() == [expected, name], "different control file " + name)

    checksum("rounding.bin", digest(load_math()))
    checksum("shard.c", sha(HERE / "native/shard.c"))
    results = {}
    for key, _, _, seed, weights, episodes in probes():
        if key not in ("A", "B", "H"):
            continue
        checksum(key + ".weights", digest(weights))
        baseline = parse(io.StringIO(gzip.decompress(episodes).decode()))
        data = {
            "training_seed": 241031,
            "eval_seed": seed,
            "policy": digest(weights),
            "original_file": digest(episodes),
            "mac": summarize(baseline, 1024),
        }
        for mode in ("local", "control"):
            require(next(it) == f"ARM {key} {mode} {seed} 1024", "wrong group")
            rows = []
            for offset in range(0, 1024, 4):
                require(next(it) == f"GROUP {offset}", "missing lanes")
                csv_text = "\n".join(next(it) for _ in range(5))
                rows.extend(sorted(parse(io.StringIO(csv_text), offset)))
            stats = summarize(rows, 1024)
            earlier = previous(folder, key, mode)
            deltas = [b[2] - a[2] for a, b in zip(baseline, rows, strict=True)]
            changes = [a[0] for a, b in zip(baseline, rows, strict=True) if a != b]
            data[mode] = {
                "summary": stats,
                "same_first_32_as_unsplit": rows[:32] == earlier,
                "rows_different": len(changes),
                "scores_different": sum(x != 0 for x in deltas),
                "points_difference": sum(deltas),
                "mean_difference": sum(deltas) / 1024.0,
                "maximum_absolute_difference": max(abs(x) for x in deltas),
                "mean_absolute_difference": sum(abs(x) for x in deltas) / 1024.0,
                "changed_lanes": changes,
                "rows_sha256": digest(json.dumps(rows).encode()),
            }
        results[key] = data
    require(
        next(it, None) is None and len(results) == 3, "unexpected population coverage"
    )
    return {"diagnostic_only": True, "cuda_executed": False, "policies": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=SCORES)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    data = population(args.folder)
    target = args.folder / "population.json"
    if args.write:
        dump(target, data)
    require(read(target) == data, "host summary mismatch")
    for key, row in data["policies"].items():
        for mode in ("local", "control"):
            require(row[mode]["same_first_32_as_unsplit"], "different unsplit prefix")
            print(
                key,
                mode,
                row[mode]["rows_different"],
                "changed rows",
                row[mode]["mean_difference"],
                "mean score delta",
            )
