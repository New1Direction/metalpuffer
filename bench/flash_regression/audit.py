#!/usr/bin/env python3
"""Recompute release controls and strict per-iteration Duel comparisons offline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from random import Random
import re
from statistics import mean, median
import struct
import subprocess
import sys
import tempfile
import zipfile

from run import (
    HERE,
    PINS,
    RECIPE,
    ENGINE,
    KINDS,
    LIMIT,
    commands,
    evaluate,
    flags,
    git,
    other,
    read,
    require,
    schedule,
    sha,
)
from instrument import patch

sys.path.insert(0, str(HERE.parent))
from summarize import parse_out

TIMING = {"elapsed_s", "sps", "trained_sps", "rollout_ms", "gae_ms", "train_ms", "sync_ms"}
WINDOW = {"ep_return", "ep_len", "win_rate", "ko_rate"}
FIELDS = TIMING | {
    "iter",
    "steps",
    "ep_return",
    "ep_len",
    "pg_loss",
    "vf_loss",
    "entropy",
    "kl",
    "clipfrac",
    "grad_norm",
    "lr",
    "difficulty",
}
LOG_SCHEMA = {"A": FIELDS, "B": FIELDS | {"elo", "win_rate", "ko_rate"}}
STEPS = {"A": 262144, "B": 131072}
ITERS = {"A": 1526, "B": 2289}
EPISODE = struct.Struct("<Iffff")
BATCH = struct.Struct("<I32s32s")


def sources(folder, kind):
    objects = {}
    for side, pin in PINS.items():
        r = read(folder / ("build-" + kind) / (side + ".json"))
        require(r["pin"] == pin and r["command"] == RECIPE, "build command")
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            subprocess.run(
                ["tar", "xf", "-"], input=git("archive", pin, "--", *ENGINE), cwd=home, check=True
            )
            if kind == "diagnostic":
                patch(home)
            expected = {f.relative_to(home).as_posix(): sha(f) for f in home.rglob("*") if f.is_file()}
            require(r["sources"] == expected, "wrong inputs " + side)
        objects[side] = r["binary"]
    return objects


def trace_counts(partition, workers):
    splits = list(struct.iter_unpack("<III", partition))
    require(len(splits) == ITERS["B"] * 2, "wrong split count")
    offset = chunks = 0
    for total, kind, gpu in splits:
        require(total == 32768 and kind == 0 and 0 < gpu < total and gpu % 32 == 0, "invalid split")
        require(offset + 20 <= len(workers), "missing worker assignments")
        begin, end, size, n, threads = struct.unpack_from("<5I", workers, offset)
        offset += 20
        require(
            (begin, end) == (gpu, total)
            and threads == 9
            and size == min(512, max(64, ((total - gpu + 27 * 32 - 1) // (27 * 32)) * 32))
            and n == (end - begin + size - 1) // size,
            "worker geometry",
        )
        require(
            offset + n <= len(workers) and max(workers[offset : offset + n]) < threads, "invalid worker"
        )
        offset += n
        chunks += n
    require(offset == len(workers), "ignored worker assignments")
    return len(splits), chunks


def events(blob, last):
    batches = list(BATCH.iter_unpack(blob))
    require(len(batches) == ITERS["B"], "incomplete episode stream")
    n, order, canonical = batches[-1]
    require(all(0 <= count <= 16384 for count, _, _ in batches) and n >= 512, "truncated telemetry")
    require(len(last) == n * EPISODE.size and hashlib.sha256(last).digest() == order, "final batch")
    counts = {}
    games = {}
    for i, (key, reward, length, win, ko) in enumerate(EPISODE.iter_unpack(last)):
        lane = key % 4096
        require(key // 4096 == counts.get(lane, 0) and key // 4096 < 16, "bad lane or occurrence")
        counts[lane] = counts.get(lane, 0) + 1
        require(
            math.isfinite(reward) and 1 <= length <= 128 and win in (0, 0.5, 1) and ko in (0, 1),
            "episode value",
        )
        games[key] = last[i * EPISODE.size : (i + 1) * EPISODE.size]
    require(
        hashlib.sha256(b"".join(games[k] for k in sorted(games))).digest() == canonical, "event digest"
    )
    return batches, games


def window(order, games):
    # Reproduce the mean over the original 512 slots and cast to float as in PPO.
    require(len(order) == len(games) >= 512 and set(order) == set(games), "missing episode identities")
    values = [EPISODE.unpack(games[k])[1] for k in list(order)[-512:]]
    return struct.unpack("<f", struct.pack("<f", sum(values) / 512))[0]


def updates(rows):
    return [{k: v for k, v in row.items() if k not in TIMING | WINDOW} for row in rows]


def diagnostic(z, job, train):
    follower = other(job["first"])
    schedules = []
    for f in ("split.bin", "workers.bin"):
        tape = z.read("schedule/" + f)
        require(tape == z.read(follower + "/" + f), "wrong CPU execution")
        schedules.append(tape)
    splits, chunks = trace_counts(*schedules)
    a, b = PINS
    u, v = train[a], train[b]
    require(updates(u) == updates(v), "learning or Elo diverged")
    for f in ("net.mpw", "native.ck"):
        require(
            z.read(a + "/" + f) == z.read(b + "/" + f) and z.getinfo(a + "/" + f).file_size > 0,
            "different " + f,
        )
    performance = {}
    batches = {}
    outcomes = {}
    means = {}
    for side in PINS:
        scores = z.read(side + "/eval.out").decode()
        require(
            "gpu, stochastic, fp16 vs random-policy" in scores and "1024 episodes" in scores,
            "native test",
        )
        performance[side] = float(re.search(r"return = ([-.\d]+)", scores)[1])
        batch, games = events(z.read(side + "/events.bin"), z.read(side + "/last.bin"))
        batches[side] = batch
        outcomes[side] = games
        means[side] = window(games, games)
        require(float(f"{means[side]:.5f}") == train[side][-1]["ep_return"], "original order window")
        summary = parse_out(zipfile.Path(z, side + "/train.out"))
        require(float(f"{means[side]:.3f}") == summary["ret"], "original terminal line")
    require(performance[a] == performance[b], "native scores differed")
    pairs = list(zip(batches[a], batches[b], strict=True))
    require(all(i[0] == j[0] and i[2] == j[2] for i, j in pairs), "different episode sets")
    require(outcomes[a] == outcomes[b], "different final events")
    for side in PINS:
        require(window(outcomes[side], outcomes[other(side)]) == means[side], "changed matched return")
    return dict(
        seed=job["seed"],
        recorded_on=job["first"],
        splits=splits,
        chunks=chunks,
        iterations=len(pairs),
        episodes=sum(i[0] for i, j in pairs),
        order_changed=sum(i[1] != j[1] for i, j in pairs),
        window_changed=sum(i["ep_return"] != j["ep_return"] for i, j in zip(u, v, strict=True)),
        final_before=u[-1]["ep_return"],
        final_after=v[-1]["ep_return"],
        same_order_deltas=[
            window(outcomes[k], outcomes[b]) - window(outcomes[k], outcomes[a]) for k in PINS
        ],
        final_episodes=len(outcomes[a]),
        common_score=performance[a],
        mpw=hashlib.sha256(z.read(a + "/net.mpw")).hexdigest(),
    )


def block(folder, kind, setup, refs):
    dest = folder / (kind + ("-setup" if setup else ""))
    plan = read(dest / "plan.json")
    jobs = schedule(kind, setup)
    probe = kind == "diagnostic"
    files = ["PLAN.md", "run.py"] + (["instrument.py", "replay.hpp"] if probe else [])
    require(plan["files"] == {s: sha(HERE / s) for s in files}, "changed experiment scripts")
    require(
        plan["pins"] == PINS
        and plan["jobs"] == jobs
        and plan["timeout_s"] == LIMIT
        and plan["binaries"] == {k: refs[k] for k in (KINDS if probe else ["shipping"])}
        and plan["commands"] == {k: flags(k) for k in ("A", "B")}
        and plan["kind"] == kind
        and plan["setup"] == setup
        and plan["environment"] == {"MP_NO_PSO_CACHE": "1"},
        "unexpected protocol",
    )
    require(set(x.stem for x in dest.glob("*.zip")) == {j["label"] for j in jobs}, "coverage")
    end = read(dest / "end.json")
    require(end["count"] == len(jobs) and not end["failures"], "process failures")
    result = []
    prev = 0
    for job in jobs:
        with zipfile.ZipFile(dest / (job["label"] + ".zip")) as z:
            require(len(z.namelist()) == len(set(z.namelist())), "duplicate zip members")
            data = json.loads(z.read("run.json"))
            require(data["spec"] == job and not data["failures"], job["label"])
            calls = data["calls"]
            sides = [job["first"], other(job["first"])]
            expected = [
                (
                    s,
                    kind,
                    ("record" if i == 0 else "replay") if probe else "train",
                    commands(job, probe),
                )
                for i, s in enumerate(sides)
            ]
            if probe:
                expected.extend((s, "shipping", "eval", evaluate(job["seed"])) for s in sides)
            for row, (side, program, mode, args) in zip(calls, expected, strict=True):
                require(
                    (row["side"], row["kind"], row["mode"], row["args"], row["rc"])
                    == (side, program, mode, args, 0),
                    "execution",
                )
                require(prev < row["start"] < row["stop"], "overlap or ordering")
                prev = row["stop"]
            game = job["game"]
            train = {}
            for side in sides:
                log = z.read(side + "/train.out").decode()
                require(
                    log.count("NaNs=") == 1
                    and "NaNs=NO" in log
                    and "9 CPU threads train part of each FlashPPO minibatch (auto-balanced" in log,
                    "invalid runtime",
                )
                train[side] = records = [
                    json.loads(x) for x in z.read(side + "/train.jsonl").splitlines()
                ]
                require(
                    len(records) == ITERS[game]
                    and all(
                        r.keys() == LOG_SCHEMA[game]
                        and r["iter"] == i
                        and r["steps"] == i * STEPS[game]
                        and all(math.isfinite(v) for v in r.values())
                        for i, r in enumerate(records, 1)
                    ),
                    "training logs",
                )
                if not probe:
                    summary = parse_out(zipfile.Path(z, side + "/train.out"))
                    require(
                        summary["ret"] is not None
                        and summary["sps"]
                        and summary["trained_sps"]
                        and abs(summary["ret"] - records[-1]["ep_return"]) < 0.00051
                        and abs(summary["sps"] - records[-1]["sps"]) <= 0.51
                        and abs(summary["trained_sps"] - records[-1]["trained_sps"]) <= 0.51,
                        "missing timing",
                    )
                    result.append(
                        dict(
                            game=game,
                            seed=job["seed"],
                            side=side,
                            sps=summary["sps"],
                            trained_sps=summary["trained_sps"],
                            logged_return=summary["ret"],
                            elo=summary["elo"],
                            steps=records[-1]["steps"],
                            elapsed=records[-1]["elapsed_s"],
                        )
                    )
            if probe:
                result.append(diagnostic(z, job, train))
    print("Audited", dest.name, len(jobs), "pairs")
    return result


def thresholds(result):
    # Keep the two frozen checks independent. A throughput increase cannot
    # compensate for a lower return, and the uncertainty intervals are descriptive.
    return dict(
        pass_sps=result["sps"]["after"] >= 0.98 * result["sps"]["before"],
        pass_return=result["logged_return"]["after"] >= result["logged_return"]["before"],
    )


def describe(rows):
    out = {}
    rng = Random(610303)
    for game in ("A", "B"):
        group = [r for r in rows if r["game"] == game]
        pairs = [
            (a, b) if a["side"] == "before" else (b, a)
            for a, b in zip(group[::2], group[1::2], strict=True)
        ]
        require(len(pairs) == 48 and all(a["seed"] == b["seed"] for a, b in pairs), "unpaired")
        result = {}
        for key in ("sps", "trained_sps", "logged_return") + (("elo",) if game == "B" else ()):
            a, b = ([row[i][key] for row in pairs] for i in (0, 1))
            left, right = median(a), median(b)
            result[key] = dict(before=left, after=right)
            if key in ("sps", "logged_return"):

                def estimate(indices):
                    u, v = ([x[i] for i in indices] for x in (a, b))
                    return median(v) / median(u) if key == "sps" else mean(v) - mean(u)

                vals = sorted(
                    estimate(rng.choices(range(len(pairs)), k=len(pairs))) for _ in range(20000)
                )
                result[key].update(estimate=estimate(range(len(pairs))), ci95=[vals[499], vals[19499]])
        result.update(thresholds(result))
        out[game] = result
    return out


def summarize_trace(rows):
    return dict(
        n=len(rows),
        total={
            k: sum(x[k] for x in rows)
            for k in ("splits", "chunks", "iterations", "episodes", "order_changed", "window_changed")
        },
        finals_different=sum(row["final_before"] != row["final_after"] for row in rows),
        max_matched_delta=max(abs(v) for row in rows for v in row["same_order_deltas"]),
    )


def check(folder, section, write):
    refs = {}
    sections = KINDS if section == "all" else (section,)
    for k in KINDS:
        if k == "shipping" or k in sections:
            refs[k] = sources(folder, k)
    overall = True
    for k in sections:
        block(folder, k, True, refs)
        rows = block(folder, k, False, refs)
        if k == "shipping":
            result = describe(rows)
            overall &= all(v["pass_sps"] and v["pass_return"] for v in result.values())
        else:
            result = summarize_trace(rows)
        print(json.dumps(result, indent=2))
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        for ext, body in (
            ("json", json.dumps(result, indent=2, sort_keys=True) + "\n"),
            ("csv", out.getvalue()),
        ):
            dest = folder / (k + "." + ext)
            if write:
                with dest.open("x") as stream:
                    stream.write(body)
            else:
                require(dest.read_text() == body, "summary changed")
    require(overall, "original SPS or logged-return check failed")
    print("PASS", section)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    p.add_argument("--section", choices=["all", *KINDS], default="all")
    p.add_argument("--write", action="store_true", help="save previously absent summaries")
    args = p.parse_args()
    check(args.evidence, args.section, args.write)
