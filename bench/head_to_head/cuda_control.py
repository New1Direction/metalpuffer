"""Diagnose an already failed CUDA replay. This file cannot grant eligibility."""

from __future__ import annotations

import gzip
import lzma
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from common import HERE, RAW, XP, dump, read, require, sha, source_check
from evidence import digest
from parity import PLAN, INPUTS, cases, tape_path
from canonical import CANONICAL, audit


def load_math():
    folder = RAW / "host_tests/domain"
    payload = lzma.decompress((folder / "rounding.bin.xz").read_bytes())
    signed = (folder / "exhaustive-arm.txt").read_text().splitlines()
    require(digest(payload) == signed[2].split()[0], "different host math input")
    return payload


def diagnose(folder):
    import json

    outcome = read(folder / "outcome.json")
    require(
        outcome["stage"] == "parity"
        and outcome["complete"] is False
        and outcome["eligible"] is False
        and outcome["backend"] == "cuda",
        "requires a failed native CUDA experiment",
    )
    source_check("cuda")
    observed = audit("cuda", folder)
    require(not observed["pass"], "native result did not fail this gate")
    result = {
        "diagnostic_only": True,
        "eligible": False,
        "native_result": observed,
        "description": "macOS trig rounding on the host, original CUDA device arithmetic",
        "cases": {},
    }
    target = folder / "host-control.json"
    require(not target.exists(), "previous control present")
    expected = read(CANONICAL)["runs"]
    data = load_math()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        (tmp / "rounding.bin").write_bytes(data)
        env = dict(
            os.environ,
            XP=str(XP),
            AUDIT_SRC=str(HERE / "native/cuda.cu"),
            MATH_SRC=str(HERE / "tests/math_control.c"),
        )
        subprocess.run(
            ["bash", HERE / "tests/link_control.sh"],
            cwd=tmp,
            env=env,
            timeout=1200,
            check=True,
        )
        exe = tmp / "control_cuda"
        result.update(cuda_control_sha256=sha(exe), table_sha256=digest(data))
        for name, spec, kind in cases(read(PLAN)):
            mode = (
                "edge" if kind >= 0 else ("lockstep" if name == "lockstep" else "free")
            )
            tape = gzip.decompress(tape_path(name).read_bytes())
            require(digest(tape) == read(INPUTS)[name]["sha256"], "changed input")
            command = [
                exe,
                "--ini-dir",
                XP / "reference/pufferlib/config",
                "--mode",
                mode,
                "--envs",
                str(spec["envs"]),
                "--steps",
                str(spec["steps"]),
            ]
            row = json.loads(
                subprocess.check_output(command, input=tape, cwd=tmp, timeout=1800)
            )
            row["control_host_matches_canonical"] = all(
                row[k] == expected[name][k] for k in ("ref_discrete", "ref_float")
            )
            result["cases"][name] = row
            dump(target.with_suffix(".partial"), result)
            print(
                name,
                "host matches",
                row["control_host_matches_canonical"],
                "native discrete differences",
                row["discrete_mismatch_steps"],
                flush=True,
            )
    dump(target, result)
    target.with_suffix(".partial").unlink()
    print("Diagnostic complete. The original CUDA experiment remains ineligible.")


if __name__ == "__main__":
    diagnose(Path(sys.argv[1]).resolve())
