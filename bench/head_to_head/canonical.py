"""Compare each device's local oracle to the archived arm64 CPU replay.

The signatures are summaries of the entire trajectory, not final-state hashes.
The input files and the individual component tolerances remain those of stage 1.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from common import RAW, dump, read, require, sha
from parity import validate

CANONICAL = RAW / "metal/numeric1.json"


def compare(result, canonical):
    passed = validate(result)
    require(result["pass"] == passed, "inconsistent local verdict")
    mismatches = {}
    for case, target in canonical["runs"].items():
        local = result["runs"][case]
        differences = {
            key: {"canonical": target[key], "local": local[key]}
            for key in ("ref_discrete", "ref_float")
            if local[key] != target[key]
        }
        if differences:
            mismatches[case] = differences
    return {
        "local_pass": passed,
        "reference_differences": mismatches,
        "canonical_pass": passed and not mismatches,
    }


def audit(engine, folder):
    target = read(CANONICAL)
    require(target["pass"] and validate(target), "archived CPU replay is invalid")
    reports = {}
    names = ("numeric1", "inline", "fp32") if engine == "metal" else ("parity",)
    for name in names:
        f = folder / (name + ".json")
        result = read(f)
        require(result["backend"] == engine, "different backend")
        reports[name] = {"sha256": sha(f), **compare(result, target)}
    return {
        "canonical_sha256": sha(CANONICAL),
        "reports": reports,
        "pass": all(r["canonical_pass"] for r in reports.values()),
    }


def enforce(engine, folder):
    """Also guard direct session and component commands against changed inputs."""
    verdict = audit(engine, folder)
    require(verdict["pass"], "canonical replay failed")
    require(
        verdict == read(folder / "canonical.json"),
        "unverified or changed canonical report",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=("metal", "cuda"))
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    report = audit(args.engine, args.folder)
    output = args.folder / "canonical.json"
    require(not output.exists(), "previous canonical verdict exists")
    dump(output, report)
    print("Canonical CPU replay signatures", "PASS" if report["pass"] else "FAIL")
    raise SystemExit(0 if report["pass"] else 1)
