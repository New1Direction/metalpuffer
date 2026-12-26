"""Independent arithmetic and episode reader for the four new archival CPU studies.

Uses raw integer clocks throughout. It never imports the primary interval,
contrast, CSV or campaign decision code, and cannot certify a fresh trial.
"""

from __future__ import annotations

import csv
import gzip
import math
import random
import struct
from pathlib import Path

from .common import digest, read, require, sha


def median_pair(values):
    values = sorted(values)
    return values[(len(values) - 1) // 2] + values[len(values) // 2]


def quantile40(values, q):
    i, frac = divmod((len(values) - 1) * q, 40)
    return (values[i] * (40 - frac) + values[min(i + 1, len(values) - 1)] * frac) / (40 * 4_000_000)


def estimate(twice_ns):
    """Each input represents 2 * nanoseconds, including the factorial averages."""
    n = len(twice_ns)
    require(n in (8, 30) and all(type(x) is int for x in twice_ns), "unexpected integer clock series")
    rng = random.Random(7274609)
    draws = sorted(median_pair(twice_ns[int(n * rng.random())] for _ in range(n)) for _ in range(20000))
    return dict(
        median=median_pair(twice_ns) / 4_000_000,
        low=quantile40(draws, 1),
        high=quantile40(draws, 39),
        positive=sum(x > 0 for x in twice_ns),
        ties=twice_ns.count(0),
    )


def read_games(file):
    with gzip.open(file, "rb") as fp:
        raw = fp.read(1 << 20)
    header, *games = raw.splitlines()
    require(
        header == b"env,episode,score,frames,steps,truncated" and len(games) == 1024 and len(raw) < 1 << 20,
        "wrong archival output",
    )
    sums = [0] * 4
    points = []
    for lane, line in enumerate(games):
        tokens = line.split(b",")
        require(len(tokens) == 6 and all(x.isdigit() for x in tokens), "unexpected field encoding")
        i, episode, score, frames, steps, cap = map(int, tokens)
        require(
            i == lane
            and episode == 0
            and score <= 864
            and 0 < steps <= 36000
            and 0 <= steps * 3 - frames <= 2
            and (cap == 0 or cap == 1 and steps == 36000),
            "invalid archived game",
        )
        sums = [a + b for a, b in zip(sums, (score, frames, steps, cap), strict=True)]
        points.append(score)
    return raw, dict(
        episodes=1024,
        score=sums[0] / 1024,
        frames=sums[1],
        decisions=sums[2],
        truncated=sums[3],
        minimum=min(points),
        maximum=max(points),
        max_score_episodes=points.count(864),
    )


def check_raw(source, seed, trial, name, group, policy, games, expected_probe):
    path = trial / (name + ".csv.gz")
    result = read(trial / (name + "-result.json"))
    launch = read(trial / (name + ".json"))
    raw, sums = read_games(path)
    clock = result["archive_eval_ns"]
    proof = trial / "audit"
    record = read(proof / "audit.json")
    reference = read(proof / "reference.json")
    lockstep = proof / "lockstep.bin"
    observed = lockstep.read_bytes()
    require(
        len(observed) == 1024 * 20
        and record["lockstep"]["file_sha256"] == digest(observed)
        and record["lockstep"]["probe_sha256"] == expected_probe
        and record["lockstep"]["identical"] is True,
        "wrong lockstep data",
    )
    lines = [
        f"{lane},0,{score},{frames},{steps},{cap}\n".encode()
        for lane, score, frames, steps, cap in struct.iter_unpack("<iiiii", observed)
    ]
    require(b"".join(lines) == raw.split(b"\n", 1)[1], "probe output differs from game stream")
    for frozen in [source / "episodes.csv.gz", proof / "reference.csv.gz"]:
        with gzip.open(frozen, "rb") as fp:
            require(fp.read(1 << 20) == raw, "ordered audit differs from measured output")
    command = record["command"]
    require(
        command[0:2] == ["python3", "bench/head_to_head/evaluate.py"]
        and "--crosscheck" in command
        and command[command.index("--policy") + 1] == "mpw:" + str(source / "net.mpw")
        and command[command.index("--seed") + 1] == str(seed + 7000000)
        and command[command.index("--episodes") + 1] == "1024"
        and reference["original_identical"] is True
        and record["audit"] is True
        and record["probe"] is True
        and record["decisions_checked"] == sums["decisions"]
        and sha(proof / "reference.csv.gz") == reference["episode_sha256"] == record["reference_sha256"],
        "independent archived control changed",
    )
    require(
        type(clock) is int
        and clock > 0
        and 0 < result["cpu_seconds"] <= clock / 1e9
        and launch["config"]["scorer"] == name
        and launch["seed"] == seed
        and launch["folder"] == str(path)
        and launch["archived_policy"] == str(source / "net.mpw")
        and sha(source / "net.mpw") == policy
        and digest(raw) == games == record["ordered_games"]
        and result["episode_sha256"] == sha(path)
        and reference["seed"] == result["seed"] == seed + 7000000
        and all(reference[k] == result[k] == v for k, v in sums.items()),
        "timed arm differs from oracle",
    )
    return dict(
        series=group,
        seed=seed,
        policy=policy,
        games=games,
        clock_ns=clock,
        episode_sha256=sha(path),
        control_sha256=record["reference_sha256"],
        probe=expected_probe,
        **sums,
    )


def effects(group, clocks):
    """Convert raw ns to twice-ns directly from arm definitions."""
    values = {arm + "_ms": t * 2 for arm, t in clocks.items()}
    if group == "scorers":
        values["paired_saving_ms"] = 2 * (clocks["queue"] - clocks["packed"])
    elif group == "width":
        for w in ("8", "12", "16"):
            values["width" + w + "_saving_ms"] = 2 * (clocks["width4"] - clocks["width" + w])
    elif group == "joint":
        before, wide, fused, after = [clocks[k] for k in ("base", "wide", "fused", "combined")]
        values.update(
            width_ordered_ms=2 * (before - wide),
            width_fused_ms=2 * (fused - after),
            fusion_four_ms=2 * (before - fused),
            fusion_eight_ms=2 * (wide - after),
            combined_saving_ms=2 * (before - after),
            interaction_ms=2 * (before + after - wide - fused),
            width_effect_ms=before + fused - wide - after,
            fusion_effect_ms=before + wide - fused - after,
        )
    else:
        require(group == "attribution", "unknown study")
        full, plain, common, neither = [clocks[k] for k in ("packed", "dense", "generic", "both")]
        values.update(
            sparse_ordered_ms=2 * (plain - full),
            sparse_runtime_ms=2 * (neither - common),
            projection_sparse_ms=2 * (common - full),
            projection_dense_ms=2 * (neither - plain),
            mean_sparse_effect_ms=plain + neither - full - common,
            mean_projection_effect_ms=common + neither - full - plain,
            combined_ms=2 * (neither - full),
            interaction_ms=2 * (plain + common - full - neither),
        )
    return values


def near(a, b):
    # Only compared summaries use floating precision. Clocks and game streams are exact.
    return math.isclose(a, b, rel_tol=0, abs_tol=1e-9)


def reconstruct(records, tables):
    records, tables = map(lambda f: Path(f).expanduser().resolve(), (records, tables))
    study = records / "repaired-study"
    source = study / "published"
    originals = read(source / "historical.json")["rows"]
    groups = {}
    launches = []
    for label, start, count in (
        ("scorers", 0, 30),
        ("attribution", 0, 8),
        ("width", 8, 8),
        ("joint", 16, 8),
    ):
        duo = label == "scorers"
        name = "repaired-" + label
        dest = records / ("repaired-timing" if duo else name)
        plan = read(dest / "plan.json")
        report = read(tables / (name + ".json"))
        metrics = report["summary" if duo else "statistics"]
        order = plan["order" if duo else "schedule"]
        require(
            len(order) == count
            and plan["eligible"] is False
            and report["eligible"] is False
            and sha(dest / "plan.json") == report["plan" if duo else "plan_sha256"],
            "wrong receipt length or scope",
        )
        with (tables / (name + ".csv")).open(newline="") as fp:
            reader = csv.DictReader(fp)
            require(len(set(reader.fieldnames)) == len(reader.fieldnames), "ambiguous CSV columns")
            table = list(reader)
        columns = {}
        for index, (item, row) in enumerate(zip(order, table, strict=True)):
            seed = item["seed"]
            original = originals[start + index]
            require(
                int(row["seed"]) == seed == original["seed"]
                and all(original[k] == item[k] == row[k] for k in ("policy", "games")),
                "out of cohort",
            )
            arms = (
                [item["first"], "packed" if item["first"] == "queue" else "queue"] if duo else item["arms"]
            )
            require(
                (row["first"] == arms[0] if duo else row["sequence"] == " ".join(arms))
                and len(set(arms)) == len(arms) == (2 if duo else 4),
                "permuted comparisons",
            )
            clocks = {}
            for rank, arm in enumerate(arms):
                base = dest / str(seed)
                if not duo:
                    base = base / arm
                probe = plan["probe"] if duo else plan["builds"][arm]["check"]
                result = check_raw(
                    source / str(seed),
                    seed,
                    base,
                    arm if duo else "packed",
                    label,
                    original["policy"],
                    original["games"],
                    probe,
                )
                require(
                    float(row["score"]) == result["score"] and int(row["decisions"]) == result["decisions"],
                    "wrong archived score or length",
                )
                clocks[arm] = result["clock_ns"]
                launches.append(dict(index=len(launches) + 1, order=rank + 1, arm=arm, **result))
            vals = effects(label, clocks)
            require(set(vals) == set(metrics) - {"audit_ms"}, "missing or duplicated statistic")
            for k, value in vals.items():
                require(near(float(row[k]), value / 2_000_000), "clock or contrast disagrees with row " + k)
                columns.setdefault(k, []).append(value)
        outcomes = {}
        for key, series in columns.items():
            primary = metrics[key]
            ci = primary["descriptive_median_95" if duo else "median_interval"]
            v = estimate(series)
            require(
                ci["unit"] == "historical policy"
                and ci["resamples"] == 20000
                and all(near(v[k], ci[k]) for k in ("low", "high"))
                and near(v["median"], primary["median"])
                and primary["n"] == len(series)
                and (duo or v["positive"] == primary["positive"]),
                "interval mismatch " + key,
            )
            outcomes[key] = v
        groups[label] = outcomes
    require(
        len(launches) == 156 and len({x["policy"] for x in launches}) == 30,
        "unexpected number of observations",
    )
    return dict(
        kind="Independent CPU clock and ordered game reanalysis",
        eligible=False,
        training_launches=0,
        methods="Original integer nanoseconds and 20,000 bootstrap resamples over archived policies.",
        clocks=len(launches),
        policies=30,
        comparisons=sum(len(g) for g in groups.values()),
        games=len(launches) * 1024,
        decisions=sum(row["decisions"] for row in launches),
        ordered_mismatches=0,
        statistics=groups,
    ), launches
