#!/usr/bin/env python3
"""Check the recorded study offline. Audit success is separate from meeting a speed target."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from archive import BASE
from confirm import SEEDS
from oracle import HERE, N, OFFSET, ROOT, evaluate, require, run_one, sha
from trial import describe, schedule

DATA = HERE / "evidence"
BASELINE = range(265001, 265011)
CASES = [str(s) for s in range(265001, 265041)] + ["uniform"]
BITS = ("bits8fix", "bits9", "bits10", "bits11", "bits11full", "bits12")
STATS = (
    "episodes",
    "decisions",
    "truncated",
    "frames",
    "score",
    "maximum",
    "minimum",
    "max_score_episodes",
)


def load(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    require(
        manifest["base"] == BASE and manifest["selected"] == 11, "source or selection"
    )
    require(
        set(manifest["files"]) == {"measurements.json.gz", "games.zip"}, "archive set"
    )
    for name, digest in manifest["files"].items():
        require(sha(directory / name) == digest, "modified " + name)
    for name, digest in manifest["frozen"].items():
        # The integrated release has its own README. Verify the exact study
        # copy even in source archives and shallow clones without BASE.
        source = ROOT / name
        if name == "README.md" and (directory / "README.b97b089.txt").is_file():
            source = directory / "README.b97b089.txt"
        require(sha(source) == digest, "frozen source " + name)
    records = json.loads(
        gzip.decompress((directory / "measurements.json.gz").read_bytes())
    )
    for name, digest in records["confirm/plan.json"]["sources"].items():
        # Check the exact sources used in the study, including superseded
        # versions. The original digests also apply in a checkout without Git.
        source = HERE / name
        if name in ("build.sh", "worker.c", "run.py"):
            source = HERE / "history" / (name + ".txt")
        require(sha(source) == digest, "release source " + name)
    return records


def check_counts(summary, source):
    require(all(summary[k] == source[k] for k in STATS), "different episode statistics")


def episode_stats(data, digest):
    require(hashlib.sha256(data).hexdigest() == digest, "wrong episode bytes")
    text = gzip.decompress(data).decode()
    rows = evaluate.parse(io.StringIO(text), 0)
    require(evaluate.encode(rows) == text.encode(), "noncanonical CSV")
    require(
        all(t <= 36_000 and (not z or t == 36_000) for _, _, _, _, t, z in rows), "cap"
    )
    return evaluate.summarize(rows, N)


def training(records, folder, seed, weak=None):
    cmd = records[f"{folder}/command.json"]
    args, env, steps = run_one.command("gpu-short", seed, Path("$WORK") / folder)
    args = [a.replace(str(ROOT), "$REPO") for a in args]
    if weak is not None:
        steps = weak * 512 * 32
        args[args.index("--total-steps") + 1] = str(steps)
        expected = dict(
            argv=args, env=dict(env, MP_NO_PSO_CACHE="1"), weak_rollouts=weak
        )
        require(
            records[f"{folder}/weak.json"]
            == dict(rollouts=weak, seed=seed, returncode=0, success=True),
            "weak training failure",
        )
    else:
        expected = dict(
            argv=args,
            cwd="$REPO",
            workers=10,
            dynamic=True,
            preset="gpu-short",
            eval_seed=seed + OFFSET,
            MP_NO_PSO_CACHE=1,
            **env,
        )
    require(cmd == expected, "command change " + folder)
    log = records[f"{folder}/train.jsonl"]
    require(
        log["valid"]
        and log["rollouts"] * 512 * 32 == steps
        and log["last"]["steps"] == steps
        and "NaNs=NO" in records[f"{folder}/process.log"],
        "bad training " + folder,
    )
    return records[f"{folder}/net.mpw"]


def launch(records, folder, seed, files):
    policy = training(records, folder, seed)
    v = records[f"{folder}/result.json"]
    t0, t1, t2 = v["ticks"]
    require(
        0 < t0 < t1 < t2
        and (t1 - t0) / 1e9 == v["launch_to_exit_s"]
        and (t2 - t0) / 1e9 == v["launch_to_score_s"]
        and 0 < v["cpu_seconds"] <= (t2 - t1) / 1e9,
        "clock",
    )
    require(
        v["training_seed"] == seed
        and v["seed"] == seed + OFFSET
        and v["hidden"] == 32
        and v["layers"] == 1
        and v["steps"] == 2818048
        and v["mpw_sha256"] == policy,
        "policy",
    )
    name = f"{folder}/episodes.csv.gz"
    blob = files.read(name)
    require(records[name] == v["episode_sha256"], "episode hash")
    check_counts(episode_stats(blob, records[name]), v)
    return dict(
        seed=seed,
        exit=(t1 - t0) / 1e6,
        score=(t2 - t0) / 1e6,
        verify=(t2 - t1) / 1e6,
        cpu=v["cpu_seconds"] * 1e3,
        points=v["score"],
        decisions=v["decisions"],
        policy=policy,
        episodes=records[name],
    )


def confirm(records, files):
    p = records["confirm/plan.json"]
    require(
        p["training_seeds"] == SEEDS
        and p["games"] == N == 1024
        and p["eval_offset"] == OFFSET == 7000000
        and p["workers"] == 10
        and p["preset"] == "gpu-short"
        and p["ceilings_s"] == dict(verification=0.1, launch_to_score_s=0.5),
        "confirmation plan",
    )
    phases = [
        records[f"confirm/{name}.json"] for name in ("time", "crosscheck", "diagnose")
    ]
    require(all(len(a) == 30 for a in phases), "missing attempts")
    last = 0
    for seed, t, c, d in zip(SEEDS, *phases, strict=True):
        folder = f"confirm/{seed}"
        v = records[f"{folder}/result.json"]
        launch(records, folder, seed, files)
        require(v["ticks"][0] > last, "overlap or wrong order")
        last = v["ticks"][2]
        require(
            t["ok"]
            and c["ok"]
            and d["ok"]
            and t["rc"] == c["rc"] == 0
            and t["seed"] == c["seed"] == d["training_seed"] == seed
            and d["seed"] == seed + OFFSET
            and c["identical"]
            and t["sha256"]
            == c["sha256"]
            == d["episode_sha256"]
            == v["episode_sha256"],
            "attempt",
        )
        require(
            t["launch_to_exit_s"] == v["launch_to_exit_s"]
            and t["launch_to_score_s"] == v["launch_to_score_s"]
            and t["verification"] == (v["ticks"][2] - v["ticks"][1]) / 1e9,
            "timed record",
        )
        original = records[f"{folder}/crosscheck/original.csv.json"]
        require(
            original["identical"]
            and original["seed"] == seed + OFFSET
            and original["evaluator"]
            == p["binaries"]["bench/cross-platform/build/breakout_eval"]
            and original["sha256"] == t["sha256"],
            "wrong upstream judge",
        )
        check_counts(v, original)
        check_counts(v, d)
        blob = files.read(f"{folder}/episodes.csv.gz")
        for item in ("crosscheck/original", "crosscheck/queue", "checked"):
            name = f"{folder}/{item}.csv.gz"
            require(
                files.read(name) == blob and records[name] == t["sha256"],
                "different " + name,
            )


def corpus(records, files):
    digests = set()
    for i, name in enumerate(CASES):
        seed = 265001 + i
        if i < 10:
            v = launch(records, "baseline/" + name, seed, files)
            digests.add(v["policy"])
        elif name != "uniform":
            weak = (1, 8, 40, 100, 140)[(i - 10) // 6]
            digests.add(training(records, "baseline/" + name, seed, weak))
        prefix = "baseline/oracle/" + name + ".csv"
        info = records[prefix + ".json"]
        expected = files.read(prefix + ".gz")
        require(
            info["seed"] == seed + OFFSET
            and info["evaluator"]
            == records["confirm/plan.json"]["binaries"][
                "bench/cross-platform/build/breakout_eval"
            ]
            and info["sha256"] == records[prefix + ".gz"],
            "oracle",
        )
        check_counts(info, episode_stats(expected, info["sha256"]))
        if i < 10:
            require(
                info["identical"]
                and expected == files.read(f"baseline/{name}/episodes.csv.gz"),
                "baseline",
            )
    require(len(digests) == 40, "different policy count")


def identity(records, folder):
    for name in CASES:
        rec = records[f"{folder}/corpus/{name}.json"]
        original = records[f"baseline/oracle/{name}.csv.json"]
        require(
            rec["case"] == name
            and rec["seed"] == original["seed"]
            and rec["identical"]
            and rec["episode_sha256"]
            == records[f"{folder}/corpus/{name}.csv.gz"]
            == original["sha256"],
            "failed corpus " + folder,
        )
        check_counts(rec, original)


def trials(records, files):
    binaries = records["confirm/plan.json"]["binaries"]
    previous = 0
    current = binaries["bench/learning/build/queue"]
    for n in range(1, 15):
        folder = f"t{n}"
        plan = records[folder + "/plan.json"]
        result = records[folder + "/summary.json"]
        require(
            plan["number"] == n
            and plan["previous"] == previous
            and not plan["overlap"]
            and plan["binaries"][str(previous)] == current
            and plan["reference"]
            == binaries["bench/cross-platform/build/breakout_eval"]
            and plan["trainer"] == binaries["metalpuffer"]
            and plan["seed_offset"] == OFFSET
            and plan["jobs"] == [list(row) for row in schedule(n)],
            "wrong control or order",
        )
        require(
            result["keep"] == (folder + "/candidate.diff" not in records), "decision"
        )
        if n == 13:
            require(
                result == dict(failures=CASES, keep=False)
                and folder + "/paired.json" not in records,
                "failed arm",
            )
            for name in CASES:
                record = records[f"{folder}/corpus/{name}.json"]
                require(
                    not record["identical"]
                    and "incomplete CPU score" in record["error"],
                    "missing failure",
                )
            continue
        identity(records, folder)
        rows = records[folder + "/paired.json"]
        for row, (seed, arm) in zip(rows, schedule(n), strict=True):
            v = launch(records, f"{folder}/pairs/{seed}-{arm}", seed, files)
            require(dict(v, arm=arm) == row, "paired launch")
        for seed, _ in schedule(n)[::2]:
            prefix = f"{folder}/pairs/{seed}-"
            require(
                records[prefix + "a/net.mpw"] == records[prefix + "b/net.mpw"]
                and files.read(prefix + "a/episodes.csv.gz")
                == files.read(prefix + "b/episodes.csv.gz"),
                "different results within pair",
            )
        require(describe(rows) == result, "modified keep or timing")
        if result["keep"]:
            previous = n
            current = plan["binaries"][str(n)]
    require(
        previous == 11 and current == binaries["bench/verification/build/verify"],
        "wrong final version",
    )
    for folder in BITS:
        identity(records, folder)


def check(records, files):
    failures = {k: v for k, v in records["jobs"].items() if v}
    require(
        failures == dict(trial13=1, buildbits8=1, vprofbuild=1),
        "missing or unreported failures",
    )
    corpus(records, files)
    trials(records, files)
    confirm(records, files)
    for s in BASELINE:
        for stage in ("profile0", "probe6", "probe9", "probe11", "floor"):
            for label in (
                ("cost.csv", "math.csv") if stage == "floor" else ("trace", "clean")
            ):
                key = f"{stage}/{s}-{label}"
                x = records[key + ".json"]
                require(
                    records[key + ".gz"]
                    == x["sha256"]
                    == records[f"baseline/{s}/episodes.csv.gz"]
                    and x["decisions"]
                    == records[f"baseline/{s}/result.json"]["decisions"],
                    "profile digest",
                )


def profiles(records):
    # Run the same accounting code as the native probe scripts on the
    # archived clock samples. No native builds required for this audit.
    from contextlib import redirect_stdout
    from tempfile import TemporaryDirectory
    import sys

    sys.path.insert(0, str(HERE / "profile"))
    import floor, profile_queue, profile_worker

    with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
        base = Path(temp)
        for stage in ("profile0", "probe11", "floor"):
            (base / stage).mkdir()
            for key, value in records.items():
                if key.startswith(stage + "/") and key.endswith(".json"):
                    (base / key).write_text(json.dumps(value))
        timings = [
            profile_queue.summarize(base / "profile0"),
            profile_worker.report(base / "probe11"),
        ]
        lower = floor.report(base / "floor")
    values = []
    for stage, rows in zip(("profile0", "probe11"), timings):
        totals = {}
        for r in rows:
            for k, v in r["timing"].items():
                totals[k] = totals.get(k, 0) + v / 1e7
        elapsed = (
            sum(records[f"{stage}/{s}-clean.json"]["total"] for s in BASELINE) / 1e7
        )
        require(abs(sum(totals.values()) - elapsed) < 1e-6, "profile total")
        values.append(totals)
    return values, lower


def observations(records):
    for stage, seeds in (("baseline", BASELINE), ("confirm", SEEDS)):
        for seed in seeds:
            r = records[f"{stage}/{seed}/result.json"]
            t0, t1, t2 = r["ticks"]
            yield dict(
                phase=stage,
                seed=seed,
                eval_seed=r["seed"],
                games=r["episodes"],
                launch_to_exit_s=(t1 - t0) / 1e9,
                launch_to_score_s=(t2 - t0) / 1e9,
                verification_s=(t2 - t1) / 1e9,
                cpu_seconds=r["cpu_seconds"],
                decisions=r["decisions"],
                frames=r["frames"],
                capped=r["truncated"],
                raw_score=r["score"],
                decisions_per_core_s=round(r["decisions"] * 1e8 / (t2 - t1), 3),
                policy_sha256=r["mpw_sha256"],
                episodes_sha256=r["episode_sha256"],
            )


def csv_table(rows):
    output = io.StringIO()
    rows = list(rows)
    writer = csv.DictWriter(output, rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def tables(records, profiles_ms, lower):
    before, after = profiles_ms
    pairs = []
    corpus_rows = []
    for n in range(1, 15):
        for v in records.get(f"t{n}/paired.json", []):
            pairs.append(
                dict(
                    trial=n,
                    control=records[f"t{n}/plan.json"]["previous"],
                    seed=v["seed"],
                    arm=v["arm"],
                    launch_to_exit_ms=v["exit"],
                    launch_to_score_ms=v["score"],
                    verification_ms=v["verify"],
                    cpu_ms=v["cpu"],
                    decisions=v["decisions"],
                    raw_score=v["points"],
                    policy_sha256=v["policy"],
                    episodes_sha256=v["episodes"],
                )
            )
    for name in CASES:
        info = records[f"baseline/oracle/{name}.csv.json"]
        row = dict(
            case=name,
            seed=info["seed"],
            rollouts=records.get(f"baseline/{name}/train.jsonl", {}).get(
                "rollouts", ""
            ),
            decisions=info["decisions"],
            truncated=info["truncated"],
            score=info["score"],
            policy_sha256=records.get(f"baseline/{name}/net.mpw", ""),
            oracle_sha256=info["sha256"],
        )
        for i in range(1, 15):
            r = records[f"t{i}/corpus/{name}.json"]
            row[f"trial_{i}"] = (
                "identical"
                if r["identical"]
                else "no output"
                if "error" in r
                else "different"
            )
        corpus_rows.append(row)
    costs = [
        dict(
            component=k,
            before_ms=before.get(k, 0),
            before_pct=100 * before.get(k, 0) / sum(before.values()),
            after_ms=after.get(k, 0),
            after_pct=100 * after.get(k, 0) / sum(after.values()),
        )
        for k in sorted(set(before) | set(after))
    ]
    return {
        "launches.csv": csv_table(observations(records)),
        "pairs.csv": csv_table(pairs),
        "corpus.csv": csv_table(corpus_rows),
        "components.csv": csv_table(costs),
        "floor.json": json.dumps(lower, sort_keys=True, indent=2) + "\n",
    }


def audit(directory, write=False):
    records = load(directory)
    with ZipFile(directory / "games.zip") as files:
        check(records, files)
    timings, lower = profiles(records)
    for name, data in tables(records, timings, lower).items():
        target = directory / name
        if write:
            target.write_text(data)
        else:
            require(target.read_text() == data, "changed table " + name)
    print(
        "PASS evidence audit. 41 reference cases, 13 eligible trials, 130 pairs, 30/30 dual crosschecks."
    )
    print(
        "Recorded failures include trial 13 (incomplete output on 41 cases) and two probe build errors."
    )
    obs = list(observations(records))
    for phase in ("baseline", "confirm"):
        for name in (
            "verification_s",
            "launch_to_score_s",
            "launch_to_exit_s",
            "decisions_per_core_s",
        ):
            values = [r[name] for r in obs if r["phase"] == phase]
            print(
                f"{phase} {name} median {median(values):.9f} maximum {max(values):.9f}"
            )
    print(
        "Empirical optimistic loop cost, ms", round(lower["best"]["cpu_slots"]["ms"], 3)
    )
    for name, bound in [("verification_s", 0.1), ("launch_to_score_s", 0.5)]:
        hit = median(r[name] for r in obs if r["phase"] == "confirm") < bound
        print(f"TARGET {name} < {bound:.3f} s", "MET" if hit else "MISSED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write-tables", action="store_true")
    parser.add_argument("--data", type=Path, default=DATA)
    opts = parser.parse_args()
    audit(opts.data, opts.write_tables)
