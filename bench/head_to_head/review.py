"""Independent checks for the diagnostic, resource and provenance data."""

from __future__ import annotations

import csv
import gzip
import math
import struct
import zipfile

from canonical import audit
from common import CONFIG, HERE, RAW, ROOT, XP, MANIFESTS, read, require, sha
from design import P
import diagnostic
from evidence import PHASES, digest, read_episodes, same
import sampler


def check_control():
    folder = RAW / "invalidated/v1"
    original = read(folder / "protocol.json")
    original.update(
        version=original["version"] + 1,
        confirm_start=original["confirm_start"] + original["confirm_count"],
    )
    require(original == P, "changed protocol outside the amendment")
    d = read(folder / "invalidated.json")
    require(
        d["eligible"] is False and d["thermal_started"] is False, "withdrawal changed"
    )
    for phase in ("smoke", "tuning", "confirm"):
        base = folder / phase
        jobs = read(base / "plan.json")["jobs"]
        entries = (
            d["confirm"]
            if phase == "confirm"
            else read(base / "completed.json")["runs"]
        )
        count = 37 if phase == "confirm" else d[phase]
        require(
            {j["id"] for j in jobs[:count]} == set(entries), "missing withdrawn run"
        )
        for label, row in entries.items():
            run = base / label / "run.json"
            require(sha(run) == row["sha256"], "withdrawn run changed")
            r = read(run)
            if row["complete"]:
                require(
                    sha(run.parent / "evidence.zip") == r["archive_sha256"],
                    "withdrawn archive changed",
                )
            else:
                require(
                    sha(run.parent / "interrupted.zip") == row["partial"],
                    "withdrawn partial changed",
                )
    return len(d["confirm"])


def check_fixture(folder):
    fixtures = read(folder / "validation.json")
    require(set(fixtures) == {"uniform", "puffer", "mpw"}, "missing reader test")
    for key, item in fixtures.items():
        file = folder / (key + ".csv.gz")
        n = 1024 if key == "uniform" else 32
        require(
            sha(file) == item["episode_sha256"]
            and item["original_identical"]
            and item["episodes"] == n,
            "changed reader output",
        )
        for k, v in read_episodes(file.read_bytes(), n).items():
            same(v, item[k], k)
        if key != "uniform":
            data = (
                gzip.decompress((RAW / "fixtures/old_metal_s601.mpw.gz").read_bytes())
                if key == "mpw"
                else (RAW / "fixtures/old_cuda_s101.bin").read_bytes()
            )
            require(
                digest(data) == item["checkpoint_sha256"]
                and item["logits_check"]["mismatches"] == 0,
                "different reader control",
            )
    return True


def check_update(folder, backend):
    report = read(folder / "update.json")
    require(
        report["backend"] == backend
        and report["batch_sha256"] == digest(diagnostic.make_batch()),
        "different update inputs",
    )
    require(
        report["parameters"] == diagnostic.N
        and report["relative_limit"] == diagnostic.RELATIVE_LIMIT,
        "different diagnostic geometry",
    )
    require(
        set(report["vectors"]) == {"before", "after", "momentum"}, "incomplete update"
    )
    for label, expected in report["vectors"].items():
        buf = gzip.decompress((folder / (label + ".f32.gz")).read_bytes())
        require(
            digest(buf) == expected
            and len(buf) == diagnostic.N * 4
            and all(math.isfinite(x[0]) for x in struct.iter_unpack("<f", buf)),
            "changed diagnostic vector",
        )
    initial = gzip.decompress((RAW / "diagnostic/metal/before.f32.gz").read_bytes())
    require(
        (report["vectors"]["before"] == digest(initial)) == report["common_initial"],
        "inconsistent initialization",
    )
    passed = all(
        0 <= report[x]["relative_l2"] <= diagnostic.RELATIVE_LIMIT
        for x in ("after", "momentum")
    )
    require(passed == report["pass"], "different diagnostic outcome")
    return passed and report["common_initial"]


def check_components(folder, backend):
    data = read(folder / "components/components.json")
    require(
        data["backend"] == backend
        and data["gate"] == read(folder / "confirm/plan.json")["gate"],
        "component gate",
    )
    for item in data["environment"].values():
        require(item["data"]["result"]["replay_identical"], "different speed inputs")
    for k in "ABH":
        infer = data["inference"][k]
        job = read(
            folder / "confirm" / f"confirm-{k}-{P['confirm_start']}" / "run.json"
        )
        require(
            infer["checkpoint"] == job["checkpoints"][-1]["native_sha256"],
            "changed inference checkpoint",
        )
        t = sorted(infer["seconds"][infer["warm"] :])
        require(len(t) == 5 and min(t) > 0, "inference measurement count")
        same(
            infer["median_per_s"],
            infer["repeats"] * infer["batch"] / t[2],
            "inference rate",
        )
        result = data["optimization"][k]
        rows = result["gpu_ms"]
        require(
            [x["iteration"] for x in rows] == list(range(104))
            and result["excluded"] == 8,
            "component profile counts",
        )
        elapsed = sum(x["train_ms"] * 1e-3 for x in rows[8:])
        same(result["seconds"], elapsed, "optimizer elapsed")
        updates = 96 * result["updates_per_rollout"]
        same(
            result["samples_per_s"], updates * result["minibatch"] / elapsed, "PPO rate"
        )
        same(result["optimizer_updates_per_s"], updates / elapsed, "update rate")
        batch = result["last_training_batch"]
        if batch:
            hist = batch["histogram"]
            require(
                sum(hist.values()) == batch["decisions"] == P["batch"]
                and sum(int(i) * n for i, n in hist.items()) == batch["raw_sum"]
                and batch["decisions"] - hist.get("0", 0) == batch["clipped_sum"],
                "wrong training rewards",
            )
    return True


def check_sampler(folder, backend):
    info = read(folder / "sampler/report.json")
    archive = folder / "sampler/traces.zip"
    require(
        info["backend"] == backend
        and info["batch"] == sha(CONFIG / "inference.gz")
        and info["archive_sha256"] == sha(archive),
        "changed sampler inputs",
    )
    expected = set()
    shape = struct.Struct("<256f64i")
    stats = {
        "runs": 0,
        "decisions": 0,
        "native_logit_disagreement": 0,
        "export_disagreement": 0,
        "failures": [],
    }
    with zipfile.ZipFile(archive) as z:
        for phase in PHASES:
            for j in read(folder / phase / "plan.json")["jobs"]:
                name = j["id"]
                row = read(folder / phase / name / "run.json")
                if not row["complete"]:
                    continue
                expected.add(name)
                entry = info["runs"][name]
                precision = j["config"]["precision"]
                checkpoint = row["checkpoints"][-1]
                require(
                    entry["precision"] == precision
                    and entry["checkpoint"] == checkpoint["native_sha256"]
                    and entry["exported"] == checkpoint["sha256"],
                    "sampler checkpoint",
                )
                data = z.read(name + ".dat")
                require(
                    digest(data) == entry["trace"] and len(data) == 64 * shape.size,
                    "modified action trace",
                )
                direct = exported = 0
                diffs = {
                    (t, b): (u, native, a, e)
                    for t, b, u, native, a, e in entry["differences"]
                }
                require(
                    len(diffs) == len(entry["differences"]),
                    "duplicate action discrepancy",
                )
                for t, values in enumerate(shape.iter_unpack(data)):
                    for b in range(64):
                        draw = values[192 + b]
                        act = values[256 + b]
                        a = sampler.act(values[3 * b : 3 * b + 3], draw)
                        require(act in (0, 1, 2), "invalid action")
                        direct += int(a != act)
                        if (t, b) in diffs:
                            raw, native, pred, exp = diffs.pop((t, b))
                            require(
                                raw == draw
                                and native == act
                                and pred == a
                                and exp in (0, 1, 2)
                                and (exp != act or a != act),
                                "incorrect sampler discrepancy",
                            )
                            exported += int(exp != act)
                        else:
                            require(act == a, "unreported sampler discrepancy")
                ok = 1 - exported / 4096 >= P["inference"][precision]["min_agreement"]
                require(
                    not diffs
                    and entry["decisions"] == 4096
                    and entry["native_logit_disagreement"] == direct
                    and entry["export_disagreement"] == exported
                    and entry["meets_action_limit"] == ok,
                    "sampler summary",
                )
                stats["runs"] += 1
                for k in (
                    "decisions",
                    "native_logit_disagreement",
                    "export_disagreement",
                ):
                    stats[k] += entry[k]
                if not ok:
                    stats["failures"].append(name)
        require(
            sorted(z.namelist()) == sorted(n + ".dat" for n in expected)
            and set(info["runs"]) == expected,
            "missing or additional sampler tests",
        )
    return stats


def check_sources(folder):
    plan = read(folder / "confirm/plan.json")
    for key, value in plan["artifacts"].items():
        if key != "metalpuffer" and not key.startswith("bench/head_to_head/build/"):
            require(sha(ROOT / key) == value, "different source at " + key)
    if folder.resolve() == (RAW / "metal").resolve():
        hashes = read(MANIFESTS / "environment.json")["sha256"]
        src = XP / "reference/pufferlib"
        for key, f in (
            ("breakout.cu", src / "ocean/breakout/breakout.cu"),
            ("breakout.ini", src / "config/breakout.ini"),
            ("default.ini", src / "config/default.ini"),
            ("stock_metal", ROOT / "examples/puffer_breakout.metal"),
            ("evaluator", XP / "eval/breakout_eval.c"),
            ("reference", XP / "reference/breakout_ref.c"),
        ):
            require(sha(f) == hashes[key], "source manifest mismatch " + key)
        for key, f in (
            ("reference_metal", "reference_breakout.metal"),
            ("corrections", "libm.bin"),
        ):
            require(
                hashes[key] == plan["artifacts"]["bench/head_to_head/build/" + f],
                "generated input mismatch",
            )
    return True


def supplemental(folder, backend):
    fixture = (
        RAW / "fixtures/check"
        if folder.resolve() == (RAW / "metal").resolve()
        else folder / "fixtures"
    )
    canonical = audit(backend, folder)
    require(
        canonical == read(folder / "canonical.json"),
        "inconsistent canonical reference report",
    )
    return {
        "canonical": canonical["pass"],
        "sources": check_sources(folder),
        "fixtures": check_fixture(fixture),
        "matched_update": check_update(folder / "diagnostic", backend),
        "components": check_components(folder, backend),
        "sampler": check_sampler(folder, backend),
    }


def check_archive():
    import rescore

    source = RAW / "metal"
    check_control()
    summary = read(HERE / "derived/summary.json")
    replay, _ = rescore.validate(source, RAW / "rescored", "metal")
    require(summary["qualification"]["metal"] == replay, "different rescoring summary")
    require(
        not summary["paired"]
        and "Missing cuda training session" in summary["withheld"],
        "unavailable GPU comparison",
    )
    jobs = {}
    for phase in PHASES:
        for j in read(source / phase / "plan.json")["jobs"]:
            jobs[(phase, j["arm"], j["seed"])] = source / phase / j["id"] / "run.json"
    with (HERE / "derived/runs.csv").open() as f:
        for row in csv.DictReader(f):
            p = jobs.pop((row["phase"], row["arm"], int(row["seed"])))
            require(
                sha(p) == row["run_sha256"] and row["engine"] == "metal",
                "derived record",
            )
    require(not jobs, "missing trials in CSV")
    with (HERE / "derived/checkpoints.csv").open() as f:
        rows = list(csv.DictReader(f))
    require(
        len(rows) == replay["checkpoints"]
        and sum(int(r["episodes"]) for r in rows) == replay["episodes"],
        "checkpoint population",
    )
    return replay
