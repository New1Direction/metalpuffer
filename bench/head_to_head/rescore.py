#!/usr/bin/env python3
"""Independently replay every archived checkpoint on the common Mac CPU.

The original runs, including their on-host evaluation and clocks, stay read-only.
"""

from __future__ import annotations
import argparse
import copy
import gzip
import json
import platform
import subprocess
import tempfile
import zipfile
from pathlib import Path

from common import BUILD, CONFIG, ROOT, XP, dump, read, require, sha
from design import P
from evaluate import score, convert_matched
from machine import machine
from session import choose
from evidence import PHASES, archive_file, member_names, digest, read_episodes, session

KEYS = (
    "episodes",
    "truncated",
    "score",
    "score_sd",
    "minimum",
    "maximum",
    "max_score_episodes",
    "decisions",
    "frames",
)


def native_export(z, item, tmp):
    checkpoint = tmp / "native.ck"
    checkpoint.write_bytes(z.read("native.ck"))
    policy = tmp / "policy.mpw"
    subprocess.run(
        [ROOT / "metalpuffer", "--convert", checkpoint, policy],
        cwd=ROOT,
        check=True,
        capture_output=True,
        timeout=120,
    )
    data = (
        policy.read_bytes()
        if item["format"] == "mpw"
        else convert_matched(policy, item["hidden"], item["layers"])
    )
    require(digest(data) == item["sha256"], "new export differs")


def run(folder, engine, out):
    require(
        platform.system() == "Darwin" and platform.machine() == "arm64",
        "use common Apple silicon evaluator",
    )
    evidence = session(folder, engine)
    out.mkdir(parents=True, exist_ok=False)
    payload = {
        "engine": engine,
        "machine": machine("metal"),
        "session": evidence,
        "shard": sha(BUILD / "shard"),
        "full": sha(XP / "build/breakout_eval"),
        "protocol": sha(CONFIG / "protocol.json"),
        "records": {},
    }
    dump(out / "start.json", payload)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for phase in PHASES:
            for j in read(folder / phase / "plan.json")["jobs"]:
                name = j["id"]
                base = folder / phase / name
                row = read(base / "run.json")
                result = {"input_sha256": sha(base / "run.json"), "evaluations": []}
                if row["checkpoints"]:
                    with zipfile.ZipFile(archive_file(base, row)) as z:
                        for item in row["checkpoints"]:
                            weights, episodes = member_names(row, item)
                            final = item["steps"] == j["steps"]
                            policy = work / Path(weights).name
                            policy.write_bytes(z.read(weights))
                            spec = item["format"] + ":" + str(policy)
                            if final and row["complete"]:
                                log = json.loads(
                                    subprocess.check_output(
                                        [
                                            XP / "build/eval_logits",
                                            spec,
                                            "128",
                                            "--puffer-layers",
                                            str(item["layers"]),
                                        ],
                                        cwd=ROOT,
                                        timeout=60,
                                    )
                                )
                                result["batch_dependence"] = log
                                if engine == "metal":
                                    native_export(z, item, work)
                                    result["fresh_export_identical"] = True
                            # Unsplit cross-check on the first prespecified confirmation
                            # seed in each arm. All other checkpoints use normal sharding.
                            full = (
                                phase == "confirm"
                                and final
                                and j["seed"] == P["confirm_start"]
                            )
                            output = work / "episodes.gz"
                            e = score(
                                spec,
                                j["eval_seed"],
                                item["episodes"],
                                layers=item["layers"],
                                output=output,
                                crosscheck=full,
                            )
                            data = output.read_bytes()
                            old = z.read(episodes)
                            # gzip wrappers can differ across Python versions.
                            identical = gzip.decompress(data) == gzip.decompress(old)
                            e.update(
                                steps=item["steps"],
                                policy=sha(policy),
                                identical=identical,
                                content_sha256=digest(gzip.decompress(data)),
                            )
                            if not identical:
                                file = out / name / episodes
                                file.parent.mkdir(parents=True, exist_ok=True)
                                file.write_bytes(data)
                            result["evaluations"].append(e)
                payload["records"][name] = result
                dump(out / "summary.partial", payload, pretty=False)
                print(name, len(result["evaluations"]), flush=True)
    dump(out / "summary.json", payload, pretty=False)
    (out / "summary.partial").unlink()
    return validate(folder, out, engine)


def validate(folder, out, engine):
    payload = read(out / "summary.json")
    require(
        payload["engine"] == engine
        and payload["protocol"] == sha(CONFIG / "protocol.json"),
        "rescore provenance",
    )
    require(
        payload["machine"]["arch"] == "arm64"
        and payload["machine"]["soc"] == "Apple M4",
        "noncanonical rescoring host",
    )
    canonical = {}
    identical = total = population = independent = passed = 0
    for phase in PHASES:
        for j in read(folder / phase / "plan.json")["jobs"]:
            name = j["id"]
            base = folder / phase / name
            row = read(base / "run.json")
            result = payload["records"][name]
            require(
                result["input_sha256"] == sha(base / "run.json"),
                "rescore on different policy",
            )
            r = copy.deepcopy(row)
            canonical[name] = r
            if r["complete"]:
                log = result["batch_dependence"]
                require(log["compared"] > 0, "empty logit check")
                independent += int(log["mismatches"] == 0)
                passed += 1
                if engine == "metal":
                    require(result["fresh_export_identical"], "changed final export")
            with zipfile.ZipFile(archive_file(base, r)) as z:
                for item, e in zip(
                    r["checkpoints"], result["evaluations"], strict=True
                ):
                    require(
                        e["policy"] == item["sha256"]
                        and e["steps"] == item["steps"]
                        and e["seed"] == item["seed"]
                        and item["episodes"] == e["episodes"],
                        "rescore mismatch",
                    )
                    f = member_names(r, item)[1]
                    raw = z.read(f) if e["identical"] else (out / name / f).read_bytes()
                    require(
                        digest(gzip.decompress(raw)) == e["content_sha256"],
                        "bad rescored episodes",
                    )
                    summary = read_episodes(raw, e["episodes"])
                    require(
                        all(abs(e[k] - summary[k]) < 1e-9 for k in KEYS),
                        "wrong rescored summary",
                    )
                    identical += int(e["identical"])
                    total += 1
                    population += e["episodes"]
                    if (
                        phase == "confirm"
                        and j["seed"] == P["confirm_start"]
                        and e["steps"] == j["steps"]
                    ):
                        require(e["original_identical"], "missing unsplit cross-check")
                    item.update(summary)
    require(set(payload["records"]) == set(canonical), "unplanned rescoring")
    selection = choose(engine, folder, canonical)
    elected = read(folder / "selection.json")["winner"]
    report = {
        "identical": identical,
        "checkpoints": total,
        "episodes": population,
        "batch_pass": independent,
        "complete": passed,
        "winner": selection["winner"],
        "selection_identical": selection["winner"] == elected,
        "shard": payload["shard"],
        "original": payload["full"],
    }
    return report, canonical


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("backend", choices=["cuda", "metal"])
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    verdict, _ = run(a.folder.resolve(), a.backend, a.out.resolve())
    print(verdict)
    require(
        verdict["batch_pass"] == verdict["complete"] and verdict["selection_identical"],
        "evaluation gate",
    )
    if a.backend == "metal":
        require(
            verdict["identical"] == verdict["checkpoints"], "different Mac evaluation"
        )
