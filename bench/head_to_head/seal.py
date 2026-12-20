"""Make or check the offline study inventory. No mutable build products."""

import argparse
import subprocess
from pathlib import Path

from common import HERE, MANIFESTS, require, sha

SEAL = MANIFESTS / "study.sha256"


def tracked():
    data = subprocess.check_output(["git", "ls-files", "-z", "--", "."], cwd=HERE)
    result = sorted(Path(x.decode()) for x in data.split(b"\0") if x)
    return [p for p in result if HERE / p != SEAL]


def emit(paths):
    for path in paths:
        name = str(path)
        require(
            not path.is_absolute()
            and ".." not in path.parts
            and "\n" not in name
            and "\\" not in name
            and not (HERE / path).is_symlink(),
            "unsafe inventory path",
        )
        yield sha(HERE / path) + "  " + path.as_posix() + "\n"


def write():
    paths = tracked()
    require(len(paths) > 1000, "run in a staged benchmark checkout")
    tmp = SEAL.with_suffix(".tmp")
    tmp.write_text("".join(emit(paths)))
    tmp.replace(SEAL)
    return len(paths)


def verify():
    lines = SEAL.read_text().splitlines(keepends=True)
    paths = [Path(row[66:-1]) for row in lines]
    require(len(lines) > 1000 and paths == sorted(set(paths)), "invalid inventory")
    if (HERE.parents[1] / ".git").exists():
        require(paths == tracked(), "tracked file list changed")
    for row, got in zip(lines, emit(paths), strict=True):
        require(row == got, "inventory mismatch " + row[66:].strip())
    return len(paths)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--write", action="store_true", help="maintainer only, after staging changes"
    )
    args = p.parse_args()
    if args.write:
        print("Recorded", write(), "input and result hashes")
    else:
        print("PASS study inventory", verify(), "files")
