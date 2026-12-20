"""Shared paths and evidence serialization. No user names or host identifiers."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
XP = HERE.parent / "cross-platform"
BUILD = HERE / "build"
RAW = HERE / "raw"
MANIFESTS = HERE / "manifests"
CONFIG = HERE / "configs"
STOCK = ROOT / "examples/puffer_breakout.metal"


def load(file):
    return Path(file).read_text(encoding="utf-8")


def read(file):
    return json.loads(load(file))


def dump(file, data, *, pretty=True):
    file = Path(file)
    file.parent.mkdir(exist_ok=True, parents=True)
    tmp = file.with_suffix(file.suffix + ".part")
    tmp.write_text(json.dumps(data, indent=2 if pretty else None, allow_nan=False, sort_keys=True) + "\n")
    tmp.replace(file)


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def require(test, reason):
    if not test:
        raise ValueError(reason)


def capture(*args, cwd=ROOT):
    return subprocess.run(args, cwd=cwd, check=True, text=True, capture_output=True).stdout.strip()


def source_check(backend):
    pins = read(MANIFESTS / "sources.json")
    sys.path.insert(0, str(XP))
    from runner import upstream
    ref = pins["pufferlib"]
    require(upstream.pin()["commit"] == ref["head"], "different upstream pin")
    require(not upstream.verify_checkout(XP / "reference/pufferlib"), "modified reference files")
    base = pins["metalpuffer"]["head"]
    require(not capture("git", "diff", "--name-only", base, "--", "src", "shaders", "Makefile",
                        "runtime", "examples/puffer_breakout.metal", "bench/cross-platform"),
            "pinned engine, evaluator or upstream source changed")
    if backend == "cuda":
        checkout = Path(os.environ["PUFFERLIB"]).resolve()
        require(capture("git", "rev-parse", "HEAD", cwd=checkout) == ref["head"], "wrong CUDA pin")
        require(not capture("git", "status", "--porcelain", "-uno", cwd=checkout), "dirty upstream checkout")
        require(not upstream.verify_checkout(checkout), "upstream does not match vendored CPU reference")
