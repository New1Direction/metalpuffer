"""Stage pinned translation units and replay inputs for an offline Linux build."""

import argparse
import gzip
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import HERE, BUILD, XP, require, read, sha, dump
from cuda_build import diagnostic, update, profile
from parity import cases, tape_path, PLAN, INPUTS
from evidence import digest


def stage(dest, up):
    dest.mkdir(parents=True, exist_ok=False)
    hashes = read(BUILD / "cuda_sources.json")
    instr = BUILD / "cuda"
    shutil.copy2(up / "build.sh", dest)
    for name in ("src", "vendor"):
        shutil.copytree(up / name, dest / name)
    shutil.copytree(up / "ocean/breakout", dest / "ocean/breakout")
    shutil.copy2(HERE / "native/boundary.hpp", dest / "src")
    base = dest / "src/pufferl.cu"
    for group, hook in [
        ("stock", None),
        ("puffer", None),
        ("trace", diagnostic),
        ("profile", profile),
        ("update", update),
    ]:
        if group != "stock":
            shutil.copy2(instr / "src/pufferl.cu", base)
        if hook:
            hook(dest)
        require(sha(base) == hashes[group]["sha256"], "different source " + group)
        base.rename(dest / "src" / (group + ".cu"))
    for name in ("eval", "reference", "cuda", "parity"):
        shutil.copytree(XP / name, dest / name)
    for name in ("audit.hpp", "cuda.cu"):
        shutil.copy2(HERE / "native" / name, dest)
    shutil.copy2(XP / "build/breakout_cu_cut.c", dest)
    shutil.copy2(HERE.parents[1] / "runtime/puffernet.h", dest)
    for name in (
        "host_oracle.cpp",
        "math_control.c",
        "math_control.sh",
        "link_control.sh",
        "link_trainers.sh",
        "compile_units.sh",
        "run_oracle.sh",
        "host_drift.cpp",
        "diagnose_host.sh",
    ):
        shutil.copy2(HERE / "tests" / name, dest)
    h = (HERE / "native/audit.hpp").read_text()
    first = h.index("struct Fingerprint {")
    (dest / "fingerprint.hpp").write_text(h[first : h.index("\n};", first) + 3] + "\n")
    rows = []
    for name, spec, kind in cases(read(PLAN)):
        data = gzip.decompress(tape_path(name).read_bytes())
        require(digest(data) == read(INPUTS)[name]["sha256"], "changed input")
        tape = tape_path(name).stem + ".raw"
        (dest / tape).write_bytes(data)
        rows.append(f"{name} {spec['envs']} {spec['steps']} {int(kind >= 0)} {tape}")
    (dest / "cases.txt").write_text("\n".join(rows) + "\n")
    dump(
        dest / "code.json", {k: v["sha256"] for k, v in hashes.items() if "sha256" in v}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("upstream", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    stage(a.out, a.upstream)
