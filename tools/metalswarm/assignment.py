"""Recover the actual per-worker queues used on the frozen four-width study.

Instrumented runs count completions only. None of their timings are used.
A second reconstruction derives every histogram from ordered game lengths
and observed start cycles, without depending on the worker instrumentation.
"""

from __future__ import annotations

import struct
import time
from pathlib import Path

from .attribution import audit_block
from .bench import ordered_rows
from .common import (
    BUILDER,
    HERE,
    MACHINE,
    REPO,
    Blocked,
    digest,
    git,
    lock,
    read,
    require,
    run,
    seal,
    sha,
)
from .contrast import VARIANTS, WIDTH, study_name
from .legacy_replay import readiness
from .monitor import problems, sample
from .recipes import SCORER
from .report import export_table
from .validate import OFFSET, N, episode_bytes, policy
from .workspace import source_check, verify_manifest

BLOCK = 256
THREADS = 8
WORKERS = 10
WIDTHS = (4, 8, 12, 16)


def reconstruct(lengths, claims, distributions, lanes):
    """Check lane ownership, exact FIFO recycling and the complete activity histogram."""
    require(
        lanes in WIDTHS and len(lengths) == len(claims) == N and len(distributions) == WORKERS,
        "shape mismatch",
    )
    totals = [[0] * lanes for _ in range(WORKERS)]
    for steps, (worker, slot, start) in zip(lengths, claims, strict=True):
        require(0 <= worker < WORKERS and 0 <= slot < lanes and 1 <= steps <= 36000, "invalid assignment")
        local = totals[worker]
        earliest = min(local)
        require(start == earliest and slot == local.index(earliest), "slot was not the next available lane")
        local[slot] += steps
    counts = [0] * (lanes + 1)
    for row, hist in zip(totals, distributions, strict=True):
        values = sorted(row, reverse=True) + [0]
        expected = [0] + [values[n - 1] - values[n] for n in range(1, lanes + 1)]
        require(list(hist) == expected and sum(hist) == max(row), "independent queue timeline differs")
        counts = [a + b for a, b in zip(hist, counts, strict=True)]
    calls = sum(counts)
    live = sum(lengths)
    unused = calls * lanes - live
    require(live == sum(i * n for i, n in enumerate(counts)) and unused >= 0, "lost decisions")
    return dict(
        decisions=live,
        worker_decisions=list(map(sum, totals)),
        calls=calls,
        calls_by_width=counts[1:],
        workers_active=sum(max(x) > 0 for x in totals),
        unused=unused,
        assigned_slots=calls * lanes,
        loop_positions=BLOCK * calls,
        empty_block_positions=(BLOCK - THREADS * lanes) * calls,
        half_or_less=sum(counts[1 : lanes // 2 + 1]),
        tail_calls=calls - counts[-1],
        max_worker_calls=max(max(x) for x in totals),
    )


def unpack(binary, expected, lanes):
    data = Path(binary).read_bytes()
    rows_end = 20 * N
    assignments_end = rows_end + 12 * N
    require(len(data) == assignments_end + WORKERS * (lanes + 1) * 4, "truncated or extra trace data")
    rows = ordered_rows(data[:rows_end])
    require(rows == episode_bytes(expected), "instrumentation changed ordered games")
    lengths = [int(r.split(b",")[4]) for r in rows.splitlines()[1:]]
    claims = list(struct.iter_unpack("<3I", data[rows_end:assignments_end]))
    histogram = list(struct.iter_unpack(f"<{lanes + 1}I", data[assignments_end:]))
    return reconstruct(lengths, claims, histogram, lanes)


def aggregate(rows, lanes):
    part = [r for r in rows if r["lanes"] == lanes]
    require(len(part) == 8 and len({r["seed"] for r in part}) == 8, "expected eight different exports")
    data = {
        k: sum(row[k] for row in part)
        for k in (
            "calls",
            "decisions",
            "unused",
            "assigned_slots",
            "half_or_less",
            "tail_calls",
            "loop_positions",
            "empty_block_positions",
        )
    }
    hist = [sum(r["calls_by_width"][i] for r in part) for i in range(lanes)]
    require(
        data["calls"] == sum(hist) and data["decisions"] == sum((i + 1) * t for i, t in enumerate(hist)),
        "unbalanced workload",
    )
    return dict(
        lanes=lanes,
        calls_by_width=hist,
        unused_percent=100 * data["unused"] / data["assigned_slots"],
        tail_percent=100 * data["tail_calls"] / data["calls"],
        **data,
    )


def source_hashes():
    base = REPO / SCORER
    return {file.name: sha(file) for file in sorted(base.iterdir()) if file.suffix in (".c", ".h", ".sh")}


def inputs(study, paired):
    ref = read(study / "build/reference.json")
    frozen = verify_manifest(ref, full=True)
    plan = read(paired / "plan.json")
    require(study_name(plan) == WIDTH, "width block required")
    verified, rows = audit_block(ref, study / "published", paired)
    require(
        verified == read(paired / "analysis.json") and len(rows) == 8 and verified["timed"] == 32,
        "missing audited comparisons",
    )
    gpu = (frozen / "bench/cross-platform/reference/pufferlib/ocean/breakout/breakout.cu").read_text()
    require(
        f"#define BREAKOUT_BLOCK {BLOCK}\n" in gpu
        and f"#define BREAKOUT_THREADS_PER_ENV {THREADS} " in gpu,
        "upstream launch geometry changed",
    )
    return (
        ref,
        frozen,
        dict(
            kind="Untimed assignment census on archived policy exports",
            eligible=False,
            training_launches=0,
            workers=WORKERS,
            block=BLOCK,
            threads=THREADS,
            original=sha(paired / "plan.json"),
            verified=sha(paired / "analysis.json"),
            schedule=plan["schedule"],
            source=source_hashes(),
            reference=ref["digest"],
        ),
    )


def binaries(out):
    return {str(n): sha(out / str(n) / "loads") for n in WIDTHS}


def audit(study, paired, out):
    _, _, base = inputs(study, paired)
    plan = read(out / "plan.json")
    require(plan == base | dict(engine=plan["engine"], builds=binaries(out)), "different assignment plan")
    for name, value in base["source"].items():
        require(
            digest(git(REPO, "show", plan["engine"] + ":" + str(SCORER / name), binary=True)) == value,
            "instrumented source drift",
        )
    rows = []
    for item in plan["schedule"]:
        seed = item["seed"]
        d = study / "published" / str(seed)
        require(policy(d / "net.mpw") == item["policy"], "different policy")
        for arm in item["arms"]:
            lanes = VARIANTS[WIDTH][arm]["lanes"]
            folder = out / str(lanes) / str(seed)
            stats = read(folder / "resources.json")
            data = folder / "trace.bin"
            require(
                not problems(stats["before"], timing=False)
                and stats["file"] == sha(data)
                and stats["plan"] == sha(out / "plan.json")
                and stats["arm"] == arm
                and stats["seed"] == seed,
                "invalid trace receipt",
            )
            row = unpack(data, d / "episodes.csv.gz", lanes)
            rows.append(
                dict(
                    lanes=lanes,
                    seed=seed,
                    policy=item["policy"],
                    games=item["games"],
                    trace=stats["file"],
                    **row,
                )
            )
    views = [aggregate(rows, n) for n in WIDTHS]
    require(len({v["decisions"] for v in views}) == 1, "different workload")
    return dict(
        kind=base["kind"],
        eligible=False,
        timed=False,
        training_launches=0,
        plan=sha(out / "plan.json"),
        observations=len(rows),
        views=views,
        scope="Loop positions count iterations in the frozen source. No cycle or speed estimate is implied.",
    ), rows


def trace(study, paired, out, *, audit_only=False, resume=False, timeout=3600):
    study, paired, out = [Path(x).expanduser().resolve() for x in (study, paired, out)]
    if audit_only:
        verdict, _ = audit(study, paired, out)
        require(verdict == read(out / "analysis.json"), "trace report drift")
        return verdict
    require(
        timeout > 0 and not git(REPO, "status", "--porcelain", "--", "tools/metalswarm"),
        "clean tools required",
    )
    with lock(out.parent / ("." + out.name + ".lock")):
        ref, frozen, base = inputs(study, paired)
        engine = source_check()
        if not resume:
            out.mkdir(mode=0o700, parents=True, exist_ok=False)
            with lock(MACHINE, wait=True), lock(BUILDER, wait=True) as handle:
                for n in WIDTHS:
                    run(
                        [
                            "bash",
                            HERE / "scorers/build.sh",
                            HERE / "scorers",
                            frozen,
                            out / str(n),
                            n,
                            2,
                            "loads",
                        ],
                        frozen,
                        out / (str(n) + "-build.log"),
                        pass_fds=(handle.fileno(),),
                    )
                    (out / str(n) / "loads").chmod(0o500)
            seal(out / "plan.json", base | dict(engine=engine, builds=binaries(out)))
        plan = read(out / "plan.json")
        require(plan == base | dict(engine=engine, builds=binaries(out)), "changed probe study")
        deadline = time.monotonic() + timeout
        for item in plan["schedule"]:
            seed = item["seed"]
            d = study / "published" / str(seed)
            for arm in item["arms"]:
                key = str(VARIANTS[WIDTH][arm]["lanes"])
                folder = out / key / str(seed)
                binary = out / key / "loads"
                if folder.exists():
                    require((folder / "resources.json").exists(), "incomplete probe preserved")
                    continue
                if time.monotonic() >= deadline:
                    raise Blocked("load probe window expired")
                before = readiness(out, deadline)
                with lock(MACHINE, wait=True) as handle:
                    verify_manifest(ref)
                    require(
                        policy(d / "net.mpw") == item["policy"] and sha(binary) == plan["builds"][key],
                        "input changed",
                    )
                    folder.mkdir()
                    data = folder / "trace.bin"
                    run(
                        [binary, "mpw:" + str(d / "net.mpw"), seed + OFFSET, WORKERS],
                        frozen,
                        data,
                        timeout=90,
                        pass_fds=(handle.fileno(),),
                    )
                    unpack(data, d / "episodes.csv.gz", int(key))
                    seal(
                        folder / "resources.json",
                        dict(
                            before=before,
                            after=sample(out, 0.25, pressure=False),
                            file=sha(data),
                            arm=arm,
                            seed=seed,
                            plan=sha(out / "plan.json"),
                        ),
                    )
        verdict, rows = audit(study, paired, out)
        seal(out / "analysis.json", verdict)
        export_table(out / "assignments.csv", rows)
        return verdict


def witness(records):
    """Check the score-changing witness against every instrumented geometry."""
    from .collision import verify_matrix

    records = Path(records).resolve()
    target = records / "dispatch-sanity"
    schedule = read(target / "plan.json")
    plan = read(records / "repair/plan.json")
    item = plan["rows"][280]
    src = records / "repair/inputs/280"
    reference = read(records / "replication30/build/reference.json")
    builds = verify_matrix(records, extended=True)
    check = read(target / "result.json")
    require(
        item["seed"] == 8100066
        and policy(src / "net.mpw") == item["policy"]
        and not item["archive_match"]
        and item["score"] != item["archive_score"]
        and schedule
        == dict(
            engine=schedule["engine"],
            reference=reference["digest"],
            position=280,
            seed=item["seed"],
            eligibility=False,
            widths=list(WIDTHS),
            prior=builds,
        )
        and check["plan"] == sha(target / "plan.json")
        and not check["timed"]
        and check["campaign_credit"] == 0
        and check["unchanged"] == 16,
        "changed score witness",
    )
    records_checked = []
    for n in WIDTHS:
        folder = target / str(n)
        for opt in (2, 3):
            key = f"lanes{n}-O{opt}"
            binary = read(target / (key + ".json"))
            proof = f"Frozen collision regression passed for {n} lanes and 3 witnesses"
            require(
                (target / (key + "-build.log")).read_text().splitlines() == [proof, proof]
                and all(
                    sha(target / key / k) == binary[k][0] == builds[key][k] for k in ("check", "release")
                ),
                "diagnostics changed standard builds",
            )
        actual = check["widths"][str(n)]
        counts = unpack(folder / "trace.bin", src / "episodes.csv.gz", n)
        require(
            counts == actual["census"]
            and counts["decisions"] == item["decisions"]
            and actual["probe"] == sha(folder / "loads")
            and actual["trace"] == sha(folder / "trace.bin")
            and not problems(actual["before"], timing=False),
            "assignment witness drift",
        )
        records_checked.append(dict(lanes=n, probe=actual["probe"], trace=actual["trace"], **counts))
    return dict(
        kind="Scheduling probe on the historical score discrepancy",
        eligible=False,
        seed=item["seed"],
        policy=item["policy"],
        games=item["games"],
        timed=False,
        training_launches=0,
        independent_builds=check["unchanged"],
        records=records_checked,
    )
