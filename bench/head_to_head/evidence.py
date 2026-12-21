#!/usr/bin/env python3
"""Audit a portable session without requiring the original training hardware.

PASS means the records reconcile. Comparison eligibility is a separate result.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import zipfile

from common import CONFIG, HERE, MANIFESTS, RAW, ROOT, dump, read, require, sha
from design import P, boundaries, cmd, schedule
import evaluate
from parity import INPUTS, cases, tape_path, validate
import power
from session import choose
from train import clean
from runner import upstream

PHASES = ("smoke", "tuning", "confirm", "thermal")


def same(x, y, name):
    require(math.isclose(x, y, rel_tol=2e-11, abs_tol=1e-9), f"{name}: {x} vs {y}")


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def stock_source(folder):
    # The archived replay tested the exact d079611c source in sources.json.
    # A live session must still be checked against its working-tree plugin.
    if folder.resolve() in ((RAW / "metal").resolve(), (RAW / "replication").resolve()):
        return HERE / "historical/stock.metal"
    return ROOT / "examples/puffer_breakout.metal"


def check_replay(folder, engine):
    names = ["numeric1", "fp32", "inline"] if engine == "metal" else ["parity"]
    gate = {}
    for name in names:
        f = folder / (name + ".json")
        d = read(f)
        require(
            d["backend"] == engine and d["pass"] and validate(d),
            "invalid local replay " + name,
        )
        if engine == "metal":
            require(
                d["obs"] == ("fp32" if name == "fp32" else "fp16")
                and bool(d.get("jit_inliner")) == (name == "inline"),
                "wrong Metal precision or path",
            )
        else:
            require(d["obs"] == "bf16", "wrong CUDA observation storage")
        gate[name] = sha(f)
    if engine == "metal":
        original = read(folder / "stock.json")
        require(original["pass"] == validate(original), "stock replay outcome")
        require(
            original["plugin"] == sha(stock_source(folder)),
            "stock plugin changed",
        )
    return gate


def check_sources():
    require(
        not upstream.verify_checkout(
            HERE.parent / "cross-platform/reference/pufferlib"
        ),
        "different reference",
    )
    require(
        read(MANIFESTS / "sources.json")["pufferlib"]["head"]
        == upstream.pin()["commit"],
        "different PufferLib pin",
    )
    for name, _, _ in cases(read(CONFIG / "parity.json")):
        ref = read(INPUTS)[name]
        raw = gzip.decompress(tape_path(name).read_bytes())
        require(
            digest(raw) == ref["sha256"] and len(raw) == ref["bytes"],
            "replay tape " + name,
        )


def check_clock(r):
    j = r["job"]
    thermal = j["phase"] == "thermal"
    groups = boundaries(j)
    expected = [("E", 0), ("I", 0)]
    for i in groups:
        tags = "CR" if thermal and i == groups[0] else "CSR"
        if j["backend"] == "metal" and j["arm"] != "A" and i < groups[-1]:
            tags = "G" + tags
        expected.extend((tag, i) for tag in tags)
    expected.append(("D", groups[-1]))
    events = r["events"]
    require([(tag, i) for tag, i, *_ in events] == expected, "missing or extra fence")
    same(
        r["cpu_fence_s"],
        sum(events[i + 1][2] - e[2] for i, e in enumerate(events) if e[0] == "G")
        * 1e-9,
        "CPU fence",
    )
    times = [r["launch_ns"], *(e[2] for e in events), r["exit_ns"]]
    require(times == sorted(times), "clock reversal")
    require(
        max(e[3] for e in events) == r["rss_bytes"]
        and (max(e[4] for e in events) or None) == r["footprint_bytes"],
        "peak memory",
    )
    require(
        [e[2] for e in (events[0], events[1], events[-1])]
        == [r["entry_ns"], r["init_ns"], r["finish_ns"]],
        "startup / teardown events",
    )
    active = pause = save = 0
    start = r["init_ns"]
    segment = {}
    for i, s in zip(groups, r["segments"], strict=True):
        steps = i * P["batch"]
        data = {e[0]: e[2] for e in events if e[1] == i}
        require(
            s["steps"] == steps
            and s["from_ns"] == start
            and s["done_ns"] == data["C"]
            and s["resume_ns"] == data["R"]
            and s.get("saved_ns") == data.get("S"),
            "segment",
        )
        active += data["C"] - start
        pause += data["R"] - data["C"]
        save += data.get("S", data["C"]) - data["C"]
        same(s["train_s"], active * 1e-9, "active seconds")
        start = data["R"]
        segment[steps] = s
    require(r["returncode"] == 0 and r["nonfinite"] is False, "unclean training")
    require(0 < active <= P["training_timeout_seconds"] * 1e9, "active timeout")
    require(
        times[-1] - times[0] <= P["process_timeout_seconds"] * 1e9, "process timeout"
    )
    for k, v in dict(
        cold_s=times[-1] - times[0],
        launch_s=times[1] - times[0],
        init_s=times[2] - times[1],
        teardown_s=times[-1] - start,
        active_s=active,
        checkpoint_s=save,
        pause_s=pause,
    ).items():
        same(r[k], v * 1e-9, k)
    same(r["sps"], j["steps"] * 1e9 / active, "SPS")
    skip = r["segments"][0]
    same(
        r["steady_sps"],
        (j["steps"] - skip["steps"]) / (active * 1e-9 - skip["train_s"]),
        "steady rate",
    )
    for c in r["checkpoints"]:
        s = segment[c["steps"]]
        same(c["train_s"], s["train_s"], "checkpoint clock")
        if not thermal:
            require(
                s["saved_ns"] <= c["verified_ns"] <= s["resume_ns"],
                "unfenced evaluation",
            )
            same(
                c["verified_s"],
                (c["verified_ns"] - r["launch_ns"]) * 1e-9,
                "verification",
            )
            require(
                c["export_s"] + c["evaluation_s"]
                <= (c["verified_ns"] - s["saved_ns"]) * 1e-9 + 1e-8,
                "evaluation before save",
            )
        else:
            require("verified_s" not in c, "thermal scores are post hoc")


def check_inference(r, batch):
    report = r.get("inference", {})
    if report.get("error"):
        require(report["pass"] is False, "failed validation cannot qualify")
        return False
    final = r["checkpoints"][-1]
    precision = r["job"]["config"]["precision"]
    require(
        report["batch"] == batch
        and report["exported"] == final["sha256"]
        and report["checkpoint"] == final["native_sha256"]
        and report["precision"] == precision,
        "trace of wrong policy or input",
    )
    spec = P["inference"]
    n = spec["lanes"] * spec["steps"]
    require(
        report["decisions"] == n
        and report["logits"]["n"] == n * 3
        and report["hidden"]["n"] == n * 32 * final["layers"],
        "trace coverage",
    )
    tol = spec[precision]
    counts = report["different"]
    require(
        set(counts) == {"greedy", "sampled"}
        and all(0 <= x <= n for x in counts.values()),
        "action counts",
    )
    ok = (
        all(
            0 <= report[k]["relative_rms"] <= tol["relative_rms"]
            for k in ("logits", "hidden")
        )
        and 0 <= report["mean_tv"] <= tol["mean_tv"]
        and 1 - max(counts.values()) / n >= tol["min_agreement"]
        and 0
        <= report["preprocessing_max_abs"]
        <= (2**-25 if precision == "fp16" else 0)
    )
    require(ok == report["pass"], "inference verdict")
    return ok


def archive_names(c):
    stem = str(c["steps"])
    return stem + (".bin" if c["format"] == "puffer" else ".mpw"), stem + ".csv.gz"


def read_episodes(raw, n):
    with io.StringIO(gzip.decompress(raw).decode()) as f:
        return evaluate.summarize(evaluate.parse(f), n)


def check_zip(r, folder):
    j = r["job"]
    metal = j["backend"] == "metal"
    archive = folder / "evidence.zip"
    require(sha(archive) == r["archive_sha256"], "archive hash")
    expected = ["native.ck"] if metal else []
    total = 0
    with zipfile.ZipFile(archive) as z:
        for limit, c in zip(j["budgets"], r["checkpoints"], strict=True):
            final = limit == j["budgets"][-1]
            n = P["final_episodes" if final else "intermediate_episodes"]
            require(
                c["ceiling"] == limit
                and c["steps"] == limit // P["batch"] * P["batch"]
                and c["seed"] == j["eval_seed"]
                and c["layers"] == j["config"]["layers"]
                and c["hidden"] == 32,
                "wrong policy budget or evaluation seed",
            )
            require(
                c["format"] == ("mpw" if metal and j["arm"] != "A" else "puffer"),
                "wrong format",
            )
            weights, episodes = archive_names(c)
            expected.extend([weights, episodes])
            policy = z.read(weights)
            require(digest(policy) == c["sha256"], "policy hash")
            if c["format"] == "puffer":
                require(
                    len(policy) == 4 * (118 * 32 + 4 * 32 + 3 * 32 * 32 * c["layers"]),
                    "Puffer shapes",
                )
                offset = 0
            else:
                require(
                    struct.unpack_from("<5I", policy)
                    == (0x3157504D, 5, 118, 32, c["layers"]),
                    "MPW shape",
                )
                offset = 128
            require(
                all(
                    math.isfinite(x)
                    for (x,) in struct.iter_unpack("<f", policy[offset:])
                ),
                "nonfinite weights",
            )
            if not metal:
                require(
                    c["native_sha256"] == c["sha256"], "CUDA export is not lossless"
                )
            elif final:
                require(
                    digest(z.read("native.ck")) == c["native_sha256"],
                    "native checkpoint",
                )
            raw = z.read(episodes)
            require(digest(raw) == c["episode_sha256"], "episode hash")
            stats = read_episodes(raw, n)
            for k, v in stats.items():
                same(c[k], v, k)
            total += n
        require(sorted(z.namelist()) == sorted(expected), "missing or duplicate member")
    return total


def check_resources(r, folder):
    with gzip.open(folder / "sensor.csv.gz", "rt") as f:
        reader = csv.reader(f)
        require(next(reader)[:2] == ["monotonic_ns", "watts"], "sensor header")
        rows = [(int(row[0]), float(row[1])) for row in reader]
    require(all(math.isfinite(y) and y > 0 for x, y in rows), "invalid telemetry")
    require(power.metrics(rows, r) == r["power"], "power window mismatch")


def check_log(r, folder):
    j = r["job"]
    if j["backend"] == "metal":
        with gzip.open(folder / "train.jsonl.gz", "rt") as f:
            rows = [json.loads(s) for s in f]
        require(
            [row["steps"] for row in rows]
            == list(range(P["batch"], j["steps"] + 1, P["batch"])),
            "gaps in training log",
        )
        require(
            all(math.isfinite(x) for row in rows for x in row.values())
            and rows[-1] == r["last_log"],
            "nonfinite or incorrect training log",
        )
        require(
            "NaNs=NO" in (folder / "process.log").read_text().replace(" ", ""),
            "missing final numerical status",
        )
    else:
        with gzip.open(folder / "train.ini.gz", "rt") as f:
            raw = f.read()
        require(
            not upstream.resolved_mismatches(r["command"], raw), "CUDA flags changed"
        )
        require(r["last_log"]["agent_steps"] == j["steps"], "wrong CUDA log steps")
        require(
            all(
                math.isfinite(float(x))
                for line in raw.split("[metrics]")[-1].splitlines()
                if "=" in line
                for x in line.split("=", 1)[1].split(",")
                if x.strip()
            ),
            "nonfinite CUDA log",
        )


def archive_file(folder, record):
    return folder / ("evidence.zip" if record["complete"] else "partial.zip")


def member_names(record, item):
    weights, episodes = archive_names(item)
    if not record["complete"] and record["job"]["backend"] == "cuda":
        weights = f"checkpoints/breakout/{record['job']['id']}/{item['steps']:016d}.bin"
    return weights, episodes


def check_partial(r, folder):
    j = r["job"]
    require("error" in r, "missing failure reason")
    meta = read(folder / "failure.json")
    require(
        meta["input_sha256"] == sha(folder / "run.json")
        and meta["archive"] == sha(folder / "partial.zip"),
        "changed failed trial",
    )
    total = 0
    with zipfile.ZipFile(folder / "partial.zip") as z:
        for i, c in enumerate(r["checkpoints"]):
            require(
                c["ceiling"] == j["budgets"][i]
                and c["steps"] == c["ceiling"] // P["batch"] * P["batch"],
                "wrong partial step",
            )
            n = (
                P["final_episodes"]
                if c["steps"] == j["steps"]
                else P["intermediate_episodes"]
            )
            weights, episodes = member_names(r, c)
            raw = z.read(episodes)
            require(
                digest(raw) == c["episode_sha256"]
                and digest(z.read(weights)) == c["sha256"],
                "changed partial checkpoint",
            )
            for k, v in read_episodes(raw, n).items():
                same(c[k], v, k)
            require(
                c["seed"] == j["eval_seed"] and c["train_s"] <= r["active_s"] + 1e-9,
                "invalid partial time",
            )
            total += n
    return total, False


def check_run(j, folder, batch):
    r = read(folder / "run.json")
    require(j == r["job"], "job mismatch")
    if not r["complete"]:
        return check_partial(r, folder)
    work = HERE / "work" / "verify"
    args, cwd = cmd(j, work)
    require(
        [clean(arg, work) for arg in args] == r["command"]
        and clean(str(cwd), work) == r["cwd"],
        "wrong command",
    )
    require(
        r["environment"]["H2H_BOUNDARIES"] == ",".join(map(str, boundaries(j))),
        "wrong cadence",
    )
    check_clock(r)
    check_log(r, folder)
    check_resources(r, folder)
    episodes = check_zip(r, folder)
    return episodes, check_inference(r, batch)


def check_block(folder, backend, phase, winner, gate, batch):
    base = folder / phase
    plan = read(base / "plan.json")
    jobs = schedule(backend, phase, winner)
    completed = read(base / "completed.json")
    require(
        completed["plan_sha256"] == sha(base / "plan.json") and plan["jobs"] == jobs,
        "unplanned schedule",
    )
    require(
        plan["gate"] == gate and plan["selection"] == winner, "parity/selection changed"
    )
    for f in (
        "configs/arms.json",
        "configs/inference.gz",
        "configs/protocol.json",
        "configs/parity.json",
        "BENCHMARK_PLAN.md",
        "manifests/sources.json",
    ):
        require(
            plan["artifacts"][(HERE / f).relative_to(ROOT).as_posix()] == sha(HERE / f),
            "changed protocol " + f,
        )
    if backend == "metal":
        k = "bench/head_to_head/build/reference_breakout.metal"
        require(
            all(
                read(folder / (n + ".json"))["plugin"] == plan["artifacts"][k]
                for n in ("numeric1", "inline", "fp32")
            ),
            "mismatched Metal source",
        )
    result = {
        "scheduled": len(jobs),
        "complete": 0,
        "inference": 0,
        "episodes": 0,
        "failures": [],
    }
    require(
        set(completed["runs"])
        == {j["id"] for j in jobs}
        == {f.name for f in base.iterdir() if f.is_dir()},
        "unreported trial or missing scheduled run",
    )
    prev = 0
    for j in jobs:
        trial = base / j["id"]
        row = completed["runs"][j["id"]]
        require(sha(trial / "run.json") == row["sha256"], "changed run")
        r = read(trial / "run.json")
        if "launch_ns" in r:
            require(prev <= r["launch_ns"], "order changed")
            prev = r.get("exit_ns", r["launch_ns"])
        require(
            r["complete"] == row["complete"]
            and row["inference"] == r.get("inference", {}).get("pass"),
            "changed completion",
        )
        try:
            episodes, passed = check_run(j, trial, batch)
        except Exception as exc:
            raise ValueError(f"{j['id']} {exc}") from exc
        result["episodes"] += episodes
        result["complete"] += int(r["complete"])
        result["inference"] += int(passed)
        if not passed:
            result["failures"].append(j["id"])
    return result, plan["artifacts"]


def session(folder, backend, phases=PHASES):
    gate = check_replay(folder, backend)
    batch = digest(gzip.decompress((CONFIG / "inference.gz").read_bytes()))
    report = {}
    first = None
    for phase in phases:
        winner = None
        if phase in ("confirm", "thermal"):
            s = choose(backend, folder)
            require(s == read(folder / "selection.json"), "different winner")
            winner = s["winner"]
        report[phase], artifacts = check_block(
            folder, backend, phase, winner, gate, batch
        )
        if first is None:
            first = artifacts
        require(first == artifacts, "changed trainer or scoring binary")
    return report


def joint_gate(metal, cuda):
    left, right = read(metal / "numeric1.json"), read(cuda / "parity.json")
    if not (validate(left) and validate(right)):
        return False
    return all(
        left["runs"][name][k] == right["runs"][name][k]
        for name in left["runs"]
        for k in ("ref_discrete", "ref_float")
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metal", type=Path)
    ap.add_argument("--cuda", type=Path)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    check_sources()
    archived = args.metal is None and args.cuda is None
    if archived:
        args.metal = RAW / "metal"
    result = {}
    for backend in ("metal", "cuda"):
        folder = getattr(args, backend)
        if folder:
            result[backend] = session(folder.resolve(), backend)
    from review import check_archive, supplemental

    result["additional"] = {
        engine: supplemental(getattr(args, engine).resolve(), engine)
        for engine in ("metal", "cuda")
        if getattr(args, engine)
    }
    if archived:
        import controls
        import headline
        import seal

        result["inventory_files"] = seal.verify()
        headline.check()
        result["historical_control"] = controls.history()
        result["host_control"] = controls.host_controls()
        result["post_study"] = controls.post_study()
        result["rescoring"] = check_archive()
    print(json.dumps(result, indent=2))
    if args.output:
        dump(args.output, result)
    print("PASS evidence integrity")
    if args.cuda and args.metal:
        print("Common environment signatures", joint_gate(args.metal, args.cuda))
        print(
            "The analysis also requires common-CPU rescoring and inference eligibility."
        )
    else:
        print("No paired comparison. Only one platform was supplied.")


if __name__ == "__main__":
    main()
