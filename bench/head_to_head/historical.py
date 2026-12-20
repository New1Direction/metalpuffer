"""Archived controls only. No historical policy can enter the training runner."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile
from statistics import mean
from common import BUILD, RAW, XP, ROOT, dump, read, require, sha
from evaluate import score
from evidence import digest, read_episodes, same

HISTORY = RAW / "historical_control"
LOCATIONS = {
    "metal": XP / "runs/metal/confirmatory-20261216",
    "cuda": XP / "runs/cuda/cuda-20261217T212322Z",
}
PROTOCOL = dict(envs=1024, episodes_per_env=1, seed=900002, max_steps=36000)


def sealed(base):
    index = base / "SHA256SUMS"
    return sha(index), {s[66:]: s[:64] for s in index.read_text().splitlines()}


def checked(base, data, path):
    src = path.relative_to(base).as_posix()
    require(sha(path) == data[src], "changed historical source " + src)
    return data[src]


def get_parity():
    base = LOCATIONS["cuda"]
    seal, entries = sealed(base)
    folder = base / "parity/20261217T212327Z"
    raw = {}
    for f in sorted(folder.glob("*.json")):
        if f.stem in ("parity_report", "speed_env_only"):
            continue
        value = checked(base, entries, f)
        d = read(f)
        # Commands with local paths and machine identifiers are not needed here.
        d.pop("command", None)
        d.pop("wall_seconds", None)
        require("RTX 5090" in d["device"], "wrong prior GPU")
        raw[f.stem] = {"original_sha256": value, "data": d}
    report = {
        "historical_only": True,
        "session": base.name,
        "original_inventory": seal,
        "source_folder": folder.relative_to(base).as_posix(),
        "records": raw,
    }
    require(len(raw) == 31, "historical diagnostic coverage")
    dump(HISTORY / "cuda_parity.json", report)
    print("Historical GPU reports", len(raw))


def get_weights():
    provenance = {
        "historical_only": True,
        "protocol": PROTOCOL,
        "sessions": {},
        "policies": {},
    }
    inputs = HISTORY / "final_exports.zip"
    with (
        tempfile.TemporaryDirectory() as tmp,
        zipfile.ZipFile(inputs, "x", compression=zipfile.ZIP_DEFLATED) as z,
    ):
        for engine, base in LOCATIONS.items():
            seal, index = sealed(base)
            provenance["sessions"][engine] = {
                "id": base.name,
                "original_inventory": seal,
            }
            prefix = base / "confirmatory" if engine == "cuda" else base
            for arm in ("defaults", "tuned"):
                for seed in range(101, 131):
                    label = f"{arm}-s{seed}"
                    directory = prefix / label
                    f = directory / "evals.json"
                    eval_hash = checked(base, index, f)
                    e = read(f)
                    require(
                        e["protocol"]["final"] == PROTOCOL,
                        "different historical schedule",
                    )
                    final = e["final_eval"]
                    ck = directory / final["file"]
                    source = checked(base, index, ck)
                    native = engine == "metal"
                    ext = "mpw" if native else "bin"
                    name = engine + "-" + label + "." + ext
                    exported = ck
                    if native:
                        exported = Path(tmp) / name
                        subprocess.run(
                            [ROOT / "metalpuffer", "--convert", ck, exported],
                            cwd=ROOT,
                            capture_output=True,
                            timeout=90,
                            check=True,
                        )
                    z.write(exported, name)
                    res = final["result"]
                    provenance["policies"][name] = {
                        "engine": engine,
                        "arm": arm,
                        "training_seed": seed,
                        "steps": final["steps"],
                        "policy_sha256": sha(exported),
                        "original_path": str(ck.relative_to(base)),
                        "source_sha256": source,
                        "original_evals_sha256": eval_hash,
                        "reference": {
                            k: res[k]
                            for k in (
                                "episodes",
                                "seed",
                                "truncated",
                                "max_score_episodes",
                                "score_mean",
                                "score_sd",
                                "score_min",
                                "score_max",
                                "agent_steps",
                            )
                        },
                    }
                    if native:
                        # The old paired CPU-vs-native check ran the exact historical
                        # evaluator on the same Mac. Its CSV includes CPU lane results.
                        csv_input = directory / "native_episodes.csv"
                        provenance["policies"][name]["control_csv_sha256"] = checked(
                            base, index, csv_input
                        )
                        with csv_input.open() as stream:
                            ref = list(csv.DictReader(stream))
                        require(
                            len(ref) == 1024, "incomplete historical CPU comparison"
                        )
                        compact = [
                            [
                                int(r[k])
                                for k in (
                                    "env",
                                    "reference_score",
                                    "reference_steps",
                                    "reference_truncated",
                                )
                            ]
                            for r in ref
                        ]
                        provenance["policies"][name]["lane_digest"] = digest(
                            json.dumps(compact).encode()
                        )
                print(engine, arm, "30 final policies", flush=True)
    provenance["converter"] = sha(ROOT / "metalpuffer")
    provenance["archive_sha256"] = sha(inputs)
    dump(HISTORY / "inputs.json", provenance)


def compact_lanes(data):
    with io.StringIO(gzip.decompress(data).decode()) as stream:
        games = csv.DictReader(stream)
        return digest(
            json.dumps(
                [
                    [int(r[k]) for k in ("env", "score", "steps", "truncated")]
                    for r in games
                ]
            ).encode()
        )


def measure(folder):
    info = read(HISTORY / "inputs.json")
    archive = HISTORY / "final_exports.zip"
    require(info["archive_sha256"] == sha(archive), "different historical policies")
    folder.mkdir(parents=True, exist_ok=False)
    report = {
        "historical_only": True,
        "input": sha(HISTORY / "inputs.json"),
        "shard": sha(BUILD / "shard"),
        "scores": {},
    }
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(archive) as z:
        for name, row in info["policies"].items():
            policy = Path(tmp) / name
            policy.write_bytes(z.read(name))
            require(sha(policy) == row["policy_sha256"], "wrong weights")
            kind = "mpw" if row["engine"] == "metal" else "puffer"
            layers = 4 if row["arm"] == "defaults" else 5
            data = folder / (name + ".csv.gz")
            result = score(
                kind + ":" + str(policy), 900002, 1024, 32, layers, output=data
            )
            result.pop("cpu_seconds")
            # The MPW file is self-describing. These CLI arguments only apply to PufferLib.
            if kind == "mpw":
                result.pop("hidden")
                result.pop("layers")
            report["scores"][name] = result
            print(
                name,
                result["score"],
                "prior",
                row["reference"]["score_mean"],
                flush=True,
            )
            dump(folder / "report.partial", report)
    dump(folder / "report.json", report)
    (folder / "report.partial").unlink()
    summary = validate(folder)
    dump(folder / "summary.json", summary)
    return summary


def validate(folder):
    index = read(HISTORY / "inputs.json")
    require(
        index["protocol"] == PROTOCOL and index["historical_only"],
        "invalid control designation",
    )
    report = read(folder / "report.json")
    require(
        report["input"] == sha(HISTORY / "inputs.json") and report["historical_only"],
        "changed control inputs",
    )
    archive = HISTORY / "final_exports.zip"
    require(sha(archive) == index["archive_sha256"], "changed historical archive")
    stats = {}
    with zipfile.ZipFile(archive) as z:
        require(
            sorted(z.namelist())
            == sorted(index["policies"])
            == sorted(report["scores"]),
            "incomplete history",
        )
        for name, p in index["policies"].items():
            require(
                digest(z.read(name)) == p["policy_sha256"], "changed historical weights"
            )
            key = p["engine"] + "-" + p["arm"]
            current = report["scores"][name]
            before = p["reference"]
            data = (folder / (name + ".csv.gz")).read_bytes()
            require(
                digest(data) == current["episode_sha256"]
                and current["seed"] == before["seed"] == 900002,
                "different history evaluation",
            )
            for k, v in read_episodes(data, 1024).items():
                same(current[k], v, "historical " + k)
            delta = abs(current["score"] - before["score_mean"])
            # Original executable reported nine significant digits. At 1,024
            # episodes even the widest rounding interval is below one raw point.
            score_match = round(before["score_mean"] * 1024) == current["score"] * 1024
            counts_match = all(
                current[a] == before[b]
                for a, b in (
                    ("minimum", "score_min"),
                    ("maximum", "score_max"),
                    ("truncated", "truncated"),
                    ("decisions", "agent_steps"),
                    ("max_score_episodes", "max_score_episodes"),
                )
            )
            old_lanes = "lane_digest" in p
            stats.setdefault(key, []).append(
                {
                    "seed": p["training_seed"],
                    "prior": before["score_mean"],
                    "now": current["score"],
                    "abs_diff": delta,
                    "score_match": score_match,
                    "counts_match": counts_match,
                    "same_lanes": (compact_lanes(data) == p["lane_digest"])
                    if old_lanes
                    else None,
                }
            )
    require(
        set(stats) == {"metal-defaults", "metal-tuned", "cuda-defaults", "cuda-tuned"},
        "missing historical arms",
    )
    totals = {}
    for key, rows in stats.items():
        require(
            sorted(r["seed"] for r in rows) == list(range(101, 131)),
            "missing historical seeds",
        )
        totals[key] = {
            "prior_mean": mean(r["prior"] for r in rows),
            "rescored_mean": mean(r["now"] for r in rows),
            "episodes": 1024 * len(rows),
            "max_absolute_vs_printed": max(r["abs_diff"] for r in rows),
            "score_sums_identical": sum(r["score_match"] for r in rows),
            "counts_identical": sum(r["counts_match"] for r in rows),
            "lane_checks": sum(r["same_lanes"] is not None for r in rows),
            "lane_checks_identical": sum(r["same_lanes"] is True for r in rows),
        }
    return totals


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "task", choices=("archive-parity", "archive-exports", "rescore", "verify")
    )
    ap.add_argument("--out", type=Path, default=HISTORY / "rescored")
    args = ap.parse_args()
    if args.task == "archive-parity":
        get_parity()
    elif args.task == "archive-exports":
        get_weights()
    elif args.task == "rescore":
        print(measure(args.out))
    else:
        print(validate(args.out))
