"""Pack this study's clocks, comparisons and failure records. No scorer reads these files."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import gzip
import json
import math
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED, ZIP_STORED

from oracle import ROOT, dump, require, sha

BASE = "b97b089bbee59b11b5aac650b93e522a0a3711f9"
FROZEN = [
    "README.md",
    "examples/puffer_breakout.metal",
    "runtime/puffernet.h",
    "bench/cross-platform/eval",
    "bench/cross-platform/reference",
    "bench/learning",
    "bench/head_to_head/evaluate.py",
    "bench/head_to_head/common.py",
]


def frozen():
    names = subprocess.check_output(
        ["git", "ls-files", "--", *FROZEN], cwd=ROOT, text=True
    )
    return {n: sha(ROOT / n) for n in names.splitlines()}


def store(archive, name, buf):
    z = ZipInfo(name)
    z.compress_type = ZIP_STORED if name.endswith(".gz") else ZIP_DEFLATED
    archive.writestr(z, buf)


def training_summary(file):
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    return dict(
        sha256=sha(file),
        rollouts=len(rows),
        last=rows[-1],
        valid=all(
            row["iter"] == i
            and row["steps"] == i * 512 * 32
            and all(math.isfinite(v) for v in row.values())
            for i, row in enumerate(rows, 1)
        ),
    )


def pack(work, out, local=None):
    def clean(s):
        return (
            s.replace(str(work), "$WORK")
            .replace(str(ROOT), "$REPO")
            .replace(str(Path.home()), "$HOME")
        )

    out.mkdir(parents=True, exist_ok=False)
    groups = r"baseline|confirm|t[0-9]+|profile0|probe(6|9|11)|floor|bits(8fix|9|10|11|11full|12)"
    records = {}
    with ExitStack() as stack:
        games = stack.enter_context(ZipFile(out / "games.zip", "x"))
        if local:
            local.parent.mkdir(parents=True, exist_ok=True)
            raw = stack.enter_context(ZipFile(local, "x"))
        for folder in sorted(work.iterdir()):
            if not folder.is_dir() or not re.fullmatch(groups, folder.name):
                continue
            for item in sorted(folder.rglob("*")):
                if item.is_symlink() or not item.is_file():
                    continue
                name = item.relative_to(work).as_posix()
                if item.suffix == ".json":
                    records[name] = json.loads(clean(item.read_text()))
                elif item.suffix == ".jsonl":
                    records[name] = training_summary(item)
                elif item.suffix == ".gz":
                    records[name] = sha(item)
                    # Keep copies of both arms of each timed pair and all
                    # confirmation crosschecks. Store hashes of repeated probes.
                    if folder.name in ("baseline", "confirm") or "/pairs/" in name:
                        store(games, name, item.read_bytes())
                elif item.suffix == ".mpw":
                    records[name] = sha(item)
                elif item.name in ("process.log", "candidate.diff", "diagnose.started"):
                    records[name] = clean(item.read_text())
                else:
                    continue
                if local:
                    data = (
                        item.read_bytes()
                        if item.suffix in (".mpw", ".gz")
                        else clean(item.read_text()).encode()
                    )
                    store(raw, name, data)
        for name in ("vprofbuild", "buildbits8", "trial13", "probeqos"):
            records[name + ".log"] = clean((work / (name + ".log")).read_text())
        records["jobs"] = {p.stem: int(p.read_text()) for p in work.glob("*.rc")}
        records["qos_probe.c"] = (work / "qos_probe.c").read_text()
    data = json.dumps(
        records, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()
    require(
        b"/Users/" not in data and b"/private/tmp/mp-" not in data,
        "unredacted absolute path",
    )
    (out / "measurements.json.gz").write_bytes(gzip.compress(data, mtime=0))
    dump(
        out / "manifest.json",
        dict(
            base=BASE,
            selected=11,
            frozen=frozen(),
            files={
                name: sha(out / name) for name in ("measurements.json.gz", "games.zip")
            },
        ),
    )
    print(len(records), "records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--local",
        type=Path,
        help="Optional ignored zip including policy exports and JSONL",
    )
    opts = parser.parse_args()
    pack(opts.work.resolve(), opts.output, opts.local)
