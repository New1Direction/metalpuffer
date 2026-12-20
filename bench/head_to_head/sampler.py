#!/usr/bin/env python3
"""Additional check of native stochastic sampling on held-out observation sequences."""

from __future__ import annotations
import argparse
import gzip
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import zipfile
from common import CONFIG, ROOT, BUILD, read, dump, require, sha
from design import mode, P
from evidence import PHASES, archive_names, digest

BATCH = P["inference"]["lanes"]
T = P["inference"]["steps"]


def act(logits, draw):
    require(0 <= draw <= 1, "invalid native RNG draw")
    ex = [math.exp(v - max(logits)) for v in logits]
    total = sum(ex)
    return 0 if draw * total < ex[0] else 1 if draw * total < ex[0] + ex[1] else 2


def compare(data, cpu, layers):
    shape = struct.Struct(f"<{4 * BATCH}f{BATCH}i")
    reference = struct.Struct(f"<{BATCH * (3 + layers * 32)}f{2 * BATCH}i")
    require(
        len(data) == T * shape.size and len(cpu) == T * reference.size,
        "incomplete sampler probe",
    )
    direct = exported = 0
    deviations = []
    for t, (row, ref) in enumerate(
        zip(shape.iter_unpack(data), reference.iter_unpack(cpu), strict=True)
    ):
        for b in range(BATCH):
            u = row[3 * BATCH + b]
            native = row[4 * BATCH + b]
            require(native in (0, 1, 2), "illegal native action")
            a = act(row[3 * b : 3 * b + 3], u)
            e = act(ref[3 * b : 3 * b + 3], u)
            direct += a != native
            exported += e != native
            if a != native or e != native:
                deviations.append([t, b, u, native, a, e])
    return dict(
        decisions=BATCH * T,
        native_logit_disagreement=direct,
        export_disagreement=exported,
        differences=deviations,
    )


def one(backend, j, folder, tmp):
    run = read(folder / "run.json")
    final = run["checkpoints"][-1]
    with zipfile.ZipFile(folder / "evidence.zip") as z:
        name = archive_names(final)[0]
        export = tmp / name
        export.write_bytes(z.read(name))
        if backend == "metal":
            native = tmp / "native.ck"
            native.write_bytes(z.read("native.ck"))
        else:
            native = export
    inp = tmp / "batch"
    cpu = tmp / "cpu"
    gpu = tmp / "samples"
    layers = j["config"]["layers"]
    precision = j["config"]["precision"]
    subprocess.run(
        [BUILD / "trace_cpu", inp, cpu, str(layers), final["format"], export],
        check=True,
        cwd=ROOT,
        timeout=60,
    )
    if "cpu" in run["inference"]:
        require(sha(cpu) == run["inference"]["cpu"], "nonreproducible CPU inference")
    env = dict(os.environ, MP_NO_PSO_CACHE="1", H2H_ACTION_PROBE="1")
    if backend == "metal":
        cwd = BUILD / mode(j) / "trace"
        args = [BUILD / "sampler", inp, gpu, str(layers), precision, native]
    else:
        cwd = BUILD / "cuda"
        args = [cwd / ("trace_" + mode(j)), inp, gpu, str(layers), native]
    result = subprocess.run(
        args, env=env, cwd=cwd, timeout=180, capture_output=True, text=True
    )
    require(result.returncode == 0, result.stderr[-1200:])
    data = gpu.read_bytes()
    values = compare(data, cpu.read_bytes(), layers)
    tolerance = P["inference"][precision]["min_agreement"]
    values.update(
        precision=precision,
        exported=sha(export),
        checkpoint=sha(native),
        trace=digest(data),
        meets_action_limit=1 - values["export_disagreement"] / values["decisions"]
        >= tolerance,
    )
    return values, data


def run(backend, folder, out):
    out.mkdir(parents=True, exist_ok=False)
    report = {"backend": backend, "batch": sha(CONFIG / "inference.gz"), "runs": {}}
    with (
        tempfile.TemporaryDirectory() as tmp,
        zipfile.ZipFile(out / "traces.zip", "x", compression=zipfile.ZIP_DEFLATED) as z,
    ):
        work = Path(tmp)
        (work / "batch").write_bytes(
            gzip.decompress((CONFIG / "inference.gz").read_bytes())
        )
        for phase in PHASES:
            for j in read(folder / phase / "plan.json")["jobs"]:
                label = j["id"]
                base = folder / phase / label
                if not read(base / "run.json")["complete"]:
                    continue
                record, data = one(backend, j, base, work)
                z.writestr(label + ".dat", data)
                report["runs"][label] = record
            dump(out / "report.partial", report)
    report.update(archive_sha256=sha(out / "traces.zip"))
    dump(out / "report.json", report)
    (out / "report.partial").unlink()
    records = list(report["runs"].values())
    print(len(records), "final checkpoints")
    for key in (
        "decisions",
        "native_logit_disagreement",
        "export_disagreement",
        "meets_action_limit",
    ):
        print(key, sum(x[key] for x in records))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("backend", choices=["metal", "cuda"])
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    run(a.backend, a.folder.resolve(), a.out.resolve())
