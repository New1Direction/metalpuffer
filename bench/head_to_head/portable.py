"""Make a portable review kit without including account settings or the work tree.

Only this Git branch and a one-commit upstream Git pack are copied. The pinned
upstream build dependency is checked before use. An installed OS toolchain,
CUDA and the system libraries remain prerequisites on an RTX host.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile

from common import HERE, ROOT, MANIFESTS, capture, read, require, sha

SPEC = read(MANIFESTS / "portable.json")
LIB = SPEC["raylib"]
PIN = read(MANIFESTS / "sources.json")["pufferlib"]["head"]
ASSET = LIB["url"].split("/")[-1]
BRANCH = "bench/head-to-head"


def raylib():
    selected = os.environ.get("PUFFER_RAYLIB")
    archive = Path(selected).resolve() if selected else HERE / "work" / ASSET
    if not selected and not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=archive.parent) as td:
            part = Path(td) / ASSET
            subprocess.run(
                ["curl", "-fsSL", "--max-time", "300", LIB["url"], "-o", part],
                check=True,
                timeout=330,
            )
            require(sha(part) == LIB["sha256"], "different Raylib release asset")
            part.replace(archive)
    require(
        archive.stat().st_size == LIB["bytes"] and sha(archive) == LIB["sha256"],
        "different Raylib asset",
    )
    return archive


def provision(folder):
    # Upstream build.sh skips its own fetch when this directory already exists.
    archive = raylib()
    sub = ASSET.removesuffix(".tar.gz")
    target = folder / sub
    with tempfile.TemporaryDirectory(dir=folder) as td:
        subprocess.run(["tar", "xzf", archive, "-C", td], check=True)
        source = Path(td) / sub
        if not target.exists():
            source.rename(target)
        else:
            for src in source.rglob("*"):
                other = target / src.relative_to(source)
                if src.is_file():
                    require(
                        sha(src) == sha(other), "changed Raylib input " + str(other)
                    )
    return {
        "tar_sha256": sha(archive),
        "static_sha256": sha(target / "lib/libraylib.a"),
    }


def restore_text(commit):
    return f"""#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if command -v sha256sum >/dev/null; then sha256sum -c CONTENTS.sha256
else shasum -a 256 -c CONTENTS.sha256; fi
if [[ -e metalpuffer || -e PufferLib ]]; then
    echo "Use a fresh directory. Existing checkout found." >&2
    exit 2
fi
git clone --quiet --branch {BRANCH} metalpuffer.bundle metalpuffer
test "$(git -C metalpuffer rev-parse HEAD)" = "{commit}"
git init -q -b 5.0 PufferLib
git -C PufferLib index-pack --stdin < upstream.pack
printf '%s\\n' '{PIN}' > PufferLib/.git/shallow
git -C PufferLib checkout -q --detach {PIN}
test "$(git -C PufferLib rev-parse 'HEAD^{{tree}}')" = "{SPEC["pufferlib_tree"]}"
git -C PufferLib fsck --no-reflogs --no-dangling
bash source_check.sh
echo 'Sources restored. See metalpuffer/bench/head_to_head/REPRODUCE.md'
"""


def wrapper(arguments):
    return f"""#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PUFFERLIB="$PWD/PufferLib" PUFFER_RAYLIB="$PWD/{ASSET}"
exec bash metalpuffer/bench/head_to_head/run_5090.sh {arguments}
"""


def upstream_pack(up, target):
    require(capture("git", "rev-parse", "HEAD", cwd=up) == PIN, "wrong checkout")
    tree = capture("git", "rev-parse", "HEAD^{tree}", cwd=up)
    require(tree == SPEC["pufferlib_tree"], "wrong upstream tree")
    listing = capture("git", "ls-tree", "-r", "-t", PIN, cwd=up)
    objs = {PIN, tree}
    for line in listing.splitlines():
        _, kind, oid = line.split("\t", 1)[0].split()
        require(kind in ("blob", "tree"), "submodule requires separate packaging")
        objs.add(oid)
    with target.open("xb") as fp:
        subprocess.run(
            ["git", "pack-objects", "--stdout", "--quiet", "--threads=2"],
            input=("\n".join(sorted(objs)) + "\n").encode(),
            stdout=fp,
            cwd=up,
            check=True,
        )


def create(up, dest):
    commit = capture("git", "rev-parse", "HEAD")
    require(
        commit == capture("git", "rev-parse", "refs/heads/" + BRANCH),
        "check out the committed benchmark branch",
    )
    require(
        not capture("git", "status", "--porcelain", "--untracked-files=no"),
        "uncommitted tracked changes",
    )
    require(
        not dest.exists() and not Path(str(dest) + ".sha256").exists(),
        "choose an unused output name",
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        base = Path(td)
        bundle = base / "metalpuffer.bundle"
        subprocess.run(
            ["git", "bundle", "create", bundle, BRANCH], cwd=ROOT, check=True
        )
        subprocess.run(["git", "bundle", "verify", bundle], cwd=ROOT, check=True)
        upstream_pack(up, base / "upstream.pack")
        (base / ASSET).write_bytes(raylib().read_bytes())
        (base / "restore.sh").write_text(restore_text(commit))
        (base / "source_check.sh").write_text(wrapper("--source-only"))
        (base / "run_5090.sh").write_text(wrapper('"$@"'))
        (base / "README.txt").write_text(
            "MetalPuffer "
            + commit
            + "\nPufferLib "
            + PIN
            + "\nRun bash restore.sh in a new directory. On a provisioned RTX 5090, run\n"
            'bash run_5090.sh --out "$PWD/rtx"\n'
            "This kit includes source and data only, plus upstream's pinned Raylib build dependency.\n"
            "No device is requested or billed by the runner. GPU parity is mandatory.\n"
        )
        inventory = base / "CONTENTS.sha256"
        inventory.write_text(
            "".join(sha(p) + "  " + p.name + "\n" for p in sorted(base.iterdir()))
        )
        with tarfile.open(dest, "x:") as tar:
            for p in sorted(base.iterdir()):
                meta = tar.gettarinfo(str(p), arcname="review/" + p.name)
                meta.uid = meta.gid = 0
                meta.uname = meta.gname = ""
                with p.open("rb") as stream:
                    tar.addfile(meta, stream)
    digest = sha(dest)
    Path(str(dest) + ".sha256").write_text(digest + "  " + dest.name + "\n")
    print("Created", dest, digest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pufferlib", type=Path)
    ap.add_argument("archive", type=Path)
    a = ap.parse_args()
    create(a.pufferlib.resolve(), a.archive.resolve())
