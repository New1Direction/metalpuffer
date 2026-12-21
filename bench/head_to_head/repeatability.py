"""Post-study reproducibility controls. No timing or performance endpoints."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import zipfile

from common import BUILD, RAW, dump, require, read, sha, source_check
from design import P, ARMS, job, cmd, boundaries
from evidence import digest, session
from machine import environment_gate, artifacts
from train import clean, export

SHARES = ["auto", "0.25", "0"]
OUT = RAW / "repeatability"


def restored(folder=RAW / "replication"):
    from review import check_update, check_fixture
    from canonical import enforce

    original = RAW / "metal"
    enforce("metal", folder)
    require(
        check_update(folder / "diagnostic", "metal")
        and check_fixture(folder / "fixtures"),
        "diagnostic or fixture failed",
    )
    summary = session(folder, "metal", ("smoke",))["smoke"]
    a = read(original / "smoke/plan.json")
    b = read(folder / "smoke/plan.json")
    require(
        a["jobs"] == b["jobs"] and not summary["failures"],
        "different smoke plan or incomplete checks",
    )
    result = {
        "for_verification_only": True,
        "original": a["commit"],
        "restored": b["commit"],
        "identical_artifacts": sum(
            a["artifacts"].get(k) == v for k, v in b["artifacts"].items()
        ),
        "artifacts": len(a["artifacts"]),
        "same_update": read(original / "diagnostic/update.json")
        == read(folder / "diagnostic/update.json"),
        "smoke": summary,
        "parity": {},
        "pairs": {},
    }
    for key in ("stock", "numeric1", "inline", "fp32"):
        left = read(original / (key + ".json"))
        right = read(folder / (key + ".json"))
        diff = [
            k for k in sorted(set(left) | set(right)) if left.get(k) != right.get(k)
        ]
        result["parity"][key] = {
            "all_cases_equal": left["runs"] == right["runs"],
            "different_record_fields": diff,
        }
    for j in a["jobs"]:
        label = j["id"]
        p, q = [f / "smoke" / label for f in (original, folder)]
        x, y = [read(f / "run.json")["checkpoints"][-1] for f in (p, q)]
        logs = [
            list(
                map(
                    json.loads,
                    gzip.decompress((f / "train.jsonl.gz").read_bytes()).splitlines(),
                )
            )
            for f in (p, q)
        ]
        fields = ("pg_loss", "vf_loss", "entropy", "kl", "clipfrac", "grad_norm")
        first = next(
            (
                i + 1
                for i, (r, s) in enumerate(zip(*logs, strict=True))
                if any(r[f] != s[f] for f in fields)
            ),
            None,
        )
        paths = []
        for d in (p, q):
            match = re.search(
                r"Rollout autotune:.*?-> (.*)", (d / "process.log").read_text()
            )
            paths.append(match.group(1) if match else None)
        result["pairs"][label] = {
            "same_policy": x["sha256"] == y["sha256"],
            "same_episodes": x["episode_sha256"] == y["episode_sha256"],
            "original_score": x["score"],
            "restored_score": y["score"],
            "first_changed_loss_metric": first,
            "selected_path": paths,
        }
    return result


def schedule():
    tasks = []
    for i, seed in enumerate(P["development"]):
        for j, arm in enumerate(ARMS["metal"]["candidates"]):
            trial = job("metal", "development", arm, seed)
            k = (i + j) % 3
            order = SHARES[k:] + SHARES[:k]
            for repeat in range(2):
                for share in order if not repeat else reversed(order):
                    key = f"{arm}-{seed}-{share}-{repeat + 1}"
                    tasks.append(
                        {
                            "id": key,
                            "trial": trial,
                            "cpu_share": share,
                            "repeat": repeat + 1,
                        }
                    )
    return tasks


def measure(folder, gate, cyclic=False):
    source_check("metal")
    plan = artifacts("metal")
    from static_chunks import BINARY, snapshot

    smoke = read(gate / "smoke/plan.json")
    require(
        plan == smoke["artifacts"] and environment_gate("metal", gate) == smoke["gate"],
        "different inputs from the local smoke block",
    )
    extra = {"cyclic": snapshot()} if cyclic else {}
    jobs = schedule()
    folder.mkdir(parents=True, exist_ok=False)
    dump(
        folder / "plan.json",
        dict(
            diagnostic_only=True,
            artifacts=plan,
            jobs=jobs,
            gate=environment_gate("metal", gate),
            **extra,
        ),
    )
    archive = folder / "data.zip"
    rows = {}
    base = {k: v for k, v in os.environ.items() if not k.startswith(("MP_", "H2H_"))}
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for t in jobs:
            j = t["trial"]
            key = t["id"]
            with tempfile.TemporaryDirectory() as temp:
                d = Path(temp)
                args, cwd = cmd(j, d)
                if cyclic:
                    args[0] = str(BINARY)
                params = dict(
                    MP_ROLLOUT_PATH="single",
                    MP_NO_PSO_CACHE="1",
                    MP_CPU_SHARE_DEBUG="1",
                    MP_CPU_SHARE=t["cpu_share"],
                    H2H_LIBM=str(BUILD / "libm.bin"),
                    H2H_BOUNDARIES=",".join(map(str, boundaries(j))),
                )
                record = rows[key] = dict(
                    complete=False,
                    policies={},
                    command=[clean(x, d) for x in args],
                    environment={k: clean(v, d) for k, v in params.items()},
                )
                try:
                    result = subprocess.run(
                        args,
                        cwd=cwd,
                        env={**base, **params},
                        timeout=120,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                    )
                    record["exit"] = result.returncode
                    log = clean(result.stdout, d)
                    z.writestr(key + "/output.log", log)
                    if (d / "train.jsonl").is_file():
                        z.write(d / "train.jsonl", key + "/train.jsonl")
                    require(
                        result.returncode == 0 and "NaNs=NO" in log.replace(" ", ""),
                        "failed launch",
                    )
                    for it in boundaries(j):
                        _, policy, _ = export(j, d, it * P["batch"])
                        z.write(policy, f"{key}/{it}.mpw")
                        record["policies"][str(it)] = sha(policy)
                    record["complete"] = True
                except Exception as exc:
                    record["failure"] = clean(str(exc), d)
                    if type(exc) is subprocess.TimeoutExpired and exc.stdout:
                        z.writestr(
                            key + "/timeout.log",
                            clean(exc.stdout.decode(errors="replace"), d),
                        )
                dump(folder / "runs.json", rows)
                print(key, record["complete"], record.get("failure", ""), flush=True)
    dump(folder / "summary.json", compare(folder, plan))


def differences(a, b):
    require(a[:128] == b[:128] and len(a) == len(b), "different network layouts")
    count = 0
    maximum = 0
    for (x,), (y,) in zip(
        struct.iter_unpack("<f", a[128:]),
        struct.iter_unpack("<f", b[128:]),
        strict=True,
    ):
        require(math.isfinite(x) and math.isfinite(y), "nonfinite weights")
        count += x != y
        maximum = max(maximum, abs(x - y))
    return dict(identical=a == b, different_values=count, max_absolute=maximum)


def compare(folder, expected=None):
    if expected is None:
        expected = read(RAW / "metal/confirm/plan.json")["artifacts"]
    runs = read(folder / "runs.json")
    plan = read(folder / "plan.json")
    tasks = schedule()
    require(
        plan["diagnostic_only"]
        and plan["jobs"] == tasks
        and plan["artifacts"] == expected
        and set(runs) == {j["id"] for j in tasks},
        "different repeatability jobs",
    )
    result = {
        "diagnostic_only": True,
        "archive": sha(folder / "data.zip"),
        "pairs": {},
        "incomplete": [],
    }
    shares = {s: {"pairs": 0, "same_after_7": 0, "same_after_16": 0} for s in SHARES}
    with zipfile.ZipFile(folder / "data.zip") as z:
        for t in tasks:
            key = t["id"]
            share = t["cpu_share"]
            record = runs[key]
            if not record["complete"]:
                result["incomplete"].append(key)
                continue
            require(
                record["exit"] == 0
                and record["environment"]["MP_CPU_SHARE"] == share
                and record["environment"]["MP_ROLLOUT_PATH"] == "single",
                "wrong repeat condition",
            )
            log = z.read(key + "/output.log").decode()
            require(
                "NaNs=NO" in log.replace(" ", "") and "Rollout autotune:" not in log,
                "unexpected training output",
            )
            if t["repeat"] == 1:
                continue
            prefix = key[:-2]
            other = prefix + "-1"
            if not runs[other]["complete"]:
                continue
            require(
                record["command"] == runs[other]["command"]
                and record["environment"] == runs[other]["environment"],
                "different paired arguments",
            )
            block = result["pairs"][prefix] = {}
            shares[share]["pairs"] += 1
            block["reported_shares"] = [
                dict(
                    re.findall(
                        r"\[cpu-mingru\] (\w+): \d+ jobs: share ([\d.]+)",
                        z.read(k + "/output.log").decode(),
                    )
                )
                for k in (other, key)
            ]
            for it in (7, 16):
                weights = []
                for k in (other, key):
                    data = z.read(f"{k}/{it}.mpw")
                    require(
                        digest(data) == runs[k]["policies"][str(it)], "changed export"
                    )
                    weights.append(data)
                delta = differences(*weights)
                block[str(it)] = delta
                shares[share][f"same_after_{it}"] += int(delta["identical"])
    result["by_share"] = shares
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("record", "verify", "restored"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--gate", type=Path)
    ap.add_argument(
        "--cyclic",
        action="store_true",
        help="record the separately built static worker diagnostic",
    )
    args = ap.parse_args()
    require(not args.cyclic or args.action == "record", "only record accepts --cyclic")
    if args.action == "record":
        require(
            args.out and args.gate,
            "pass --out for new folder and --gate for environment check folder",
        )
        measure(args.out.resolve(), args.gate.resolve(), args.cyclic)
    elif args.action == "restored":
        report = restored()
        if args.out:
            dump(args.out, report)
        print(report["smoke"], report["identical_artifacts"])
    else:
        where = args.out or OUT
        expected = (
            read(args.gate / "smoke/plan.json")["artifacts"] if args.gate else None
        )
        report = compare(where, expected)
        require(report == read(where / "summary.json"), "different repeat control")
        print(report["by_share"], report["incomplete"])
