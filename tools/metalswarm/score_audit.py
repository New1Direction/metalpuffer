"""Audit a complete score-only schedule independently of any deferred stage measurements."""

from __future__ import annotations

import random
import time
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median

from .archive_metrics import lane_workload
from .bench import lockstep_rows
from .common import MACHINE, PIN, atomic, lock, read, require, seal, sha
from .cpu_study import wait_for_idle
from .monitor import problems
from .profiling import build_queue_profile, queue_profile
from .recipes import BASE, PACKED
from .report import export_table
from .statistics import percentile, summary
from .validate import OFFSET, audit_games, episode_bytes, policy, reconcile
from .workspace import source_check, verify_manifest


def median_interval(values):
    """Descriptive bootstrap over the scheduled historical policies, never over games."""
    n = len(values)
    require(2 <= n <= 30, "wrong number of policies")
    if n <= 6:
        draws = [median(sample) for sample in product(values, repeat=n)]
        kind = "exhaustive"
    else:
        rng = random.Random(7274609)
        draws = [median(rng.choices(values, k=n)) for _ in range(20000)]
        kind = "seeded"
    return dict(
        kind=kind,
        unit="historical policy",
        resamples=len(draws),
        low=percentile(draws, 0.025),
        high=percentile(draws, 0.975),
    )


def resource_check(readings, plan, *, expected=None):
    post = [(i, s) for i, s in enumerate(readings) if "step" in s]
    order = []
    for item in plan:
        first = item["first"]
        require(first in ("queue", "packed"), "unknown scorer")
        order.extend([(item["seed"], first), (item["seed"], "queue" if first == "packed" else "packed")])
    if expected is not None:
        require(not plan, "specify only one order")
        order = expected
    require(order and [(x["seed"], x["step"]) for _, x in post] == order, "score-only order differs")
    last = -1
    warnings = []
    for i, row in post:
        require(
            i - 2 > last and all(not problems(r, timing=True) for r in readings[i - 2 : i]),
            "missing quiet interval",
        )
        last = i
        issues = problems(row, timing=True)
        if issues:
            warnings.append(dict(seed=row["seed"], arm=row["step"], issues=issues))
    return dict(
        preflight_quiet=len(post),
        postflight_warnings=warnings,
        thermal=dict(Counter(r["thermal"] for r in readings)),
        readings=len(readings),
        blocked_samples=sum(bool(r.get("issues")) for r in readings),
    )


def verify_scores(ref, packed, source, folder):
    """Reconstruct both arms and every independent audit from the original evidence."""
    source, folder, packed = map(Path, (source, folder, packed))
    verify_manifest(ref, full=True)
    plan = read(folder / "plan.json")
    result = read(folder / "result.json")
    from .score_resume import previous

    previous(folder.resolve(), plan, complete=result)
    archive = read(source / "historical.json")
    slots = plan["order"]
    n = len(slots)
    require(
        plan["kind"] == "archive CPU only" and plan["eligible"] is result["eligible"] is False,
        "score-only evidence required",
    )
    require(
        archive["release"] == PIN
        and plan["archive"] == sha(source / "historical.json")
        and plan["reference"] == ref["digest"]
        and plan["probe"] == sha(packed / "check")
        and plan["scorer"] == sha(packed / "release"),
        "different archive, scorer or reference",
    )
    require(
        len(result["rows"]) == n == result["scheduled"] and n in range(2, 31, 2), "incomplete score pairs"
    )
    arms = ["queue", "packed"] * (n // 2)
    random.Random(7274609).shuffle(arms)
    require(
        [r["first"] for r in slots] == arms and len({r["seed"] for r in slots}) == n,
        "arm randomization or cohort mismatch",
    )
    resources = resource_check(read(folder / "resources.json"), slots)
    rows = []
    for scheduled, record, stored in zip(slots, archive["rows"][:n], result["rows"], strict=True):
        seed = scheduled["seed"]
        data = source / str(seed)
        base = folder / str(seed)
        for key in ("seed", "games", "policy"):
            require(record[key] == scheduled[key] == stored[key], "cohort or policy changed")
        require(policy(data / "net.mpw") == scheduled["policy"], "MPW differs from plan")
        exp = data / "episodes.csv.gz"
        row = scheduled.copy()
        for arm in ("queue", "packed"):
            file = base / (arm + ".csv.gz")
            report = read(base / (arm + "-result.json"))
            config = read(base / (arm + ".json"))
            require(
                config["seed"] == seed
                and config["config"] == {"queue": BASE, "packed": PACKED}[arm]
                and config["scorer_path"]
                == (str(packed.resolve() / "release") if arm == "packed" else None)
                and config["reference"] == config["trainer"] == ref["root"]
                and Path(config["archived_policy"]).resolve() == (data / "net.mpw").resolve(),
                "wrong scorer input",
            )
            actual = audit_games(file, exp)
            reconcile(actual, report)
            require(
                0 < report["cpu_seconds"] <= report["archive_eval_ns"] / 1e9
                and report["seed"] == seed + OFFSET
                and report["episode_sha256"] == sha(file)
                and actual["games"] == scheduled["games"],
                "corrupt arm",
            )
            row.update(decisions=actual["decisions"], score=actual["score"])
            row[arm + "_ms"] = report["archive_eval_ns"] / 1e6
        audit = base / "audit"
        receipt = read(audit / "audit.json")
        reference = read(audit / "reference.json")
        probe = receipt["lockstep"]
        require(
            receipt["audit"] is True
            and receipt["probe"] is True
            and reference["original_identical"] is True
            and receipt["ordered_games"] == scheduled["games"]
            and reference["seed"] == seed + OFFSET
            and reference["episode_sha256"]
            == sha(audit / "reference.csv.gz")
            == receipt["reference_sha256"]
            and probe["file_sha256"] == sha(audit / "lockstep.bin")
            and probe["probe_sha256"] == plan["probe"]
            and probe["identical"] is True
            and receipt["decisions_checked"] == row["decisions"]
            and episode_bytes(audit / "reference.csv.gz")
            == lockstep_rows(audit / "lockstep.bin")
            == episode_bytes(exp),
            "crosscheck or lockstep mismatch",
        )
        row.update(paired_saving_ms=row["queue_ms"] - row["packed_ms"], audit_ms=receipt["audit_ms"])
        require(row == stored, "summary differs from raw records")
        rows.append(row)
    report = dict(
        kind="Archival CPU scoring only",
        eligible=False,
        plan=sha(folder / "plan.json"),
        outcome=sha(folder / "result.json"),
        engine=plan["engine"],
        raw_job_complete=result["complete"],
        issue=result["issue"],
        completed_pairs=n,
        resources=resources,
        decisions=sum(r["decisions"] for r in rows),
        games=n * 1024,
        faster=sum(r["paired_saving_ms"] > 0 for r in rows),
        relative_saving_percent=median(100 * r["paired_saving_ms"] / r["queue_ms"] for r in rows),
        summary={},
    )
    for name in ("queue_ms", "packed_ms", "paired_saving_ms", "audit_ms"):
        v = [r[name] for r in rows]
        report["summary"][name] = summary(v) | dict(descriptive_median_95=median_interval(v))
    return report, rows


def operating_conditions(folder, rows):
    """Post-study workload and operating context. Never filter or replace any pair."""
    readings = read(Path(folder) / "resources.json")
    plan = read(Path(folder) / "plan.json")
    resource_check(readings, plan["order"])
    require(
        len(rows) == len(plan["order"])
        and all(
            r["seed"] == s["seed"] and r["first"] == s["first"]
            for r, s in zip(rows, plan["order"], strict=True)
        ),
        "different measurement order",
    )
    require(all(b["at"] > a["at"] for a, b in zip(readings, readings[1:])), "nonmonotone resource record")
    counts = Counter()
    for sample in readings:
        if "step" in sample:
            continue
        flags = problems(sample, timing=True)
        require(flags == sample["issues"], "preflight diagnosis changed")
        if flags:
            gpu = any(x.startswith("gpu") for x in flags)
            cpu = any(x.startswith("cpu") for x in flags)
            counts["both" if gpu and cpu else "gpu" if gpu else "cpu" if cpu else "other"] += 1
    completion = [s["at"] for s in readings if "step" in s]
    gaps = [b - a for a, b in zip(completion, completion[1:])]
    count = (len(gaps) + 9) // 10
    by_order = {
        arm: summary([r["paired_saving_ms"] for r in rows if r["first"] == arm])
        for arm in ("packed", "queue")
    }
    per_decision = {
        key.removesuffix("_ms"): summary([r[key] * 1e6 / r["decisions"] for r in rows])
        for key in ("queue_ms", "packed_ms", "paired_saving_ms")
    }
    return dict(
        kind="Post-study context, all archival pairs retained",
        eligible=False,
        paired_savings_ms_by_first=by_order,
        ns_per_live_decision=per_decision,
        decisions=summary([r["decisions"] for r in rows]),
        below_cpu_budget_230ms=sum(r["packed_ms"] < 230 for r in rows),
        resource_log=sha(Path(folder) / "resources.json"),
        flags_by_processor=dict(counts),
        postflight_gap_s=summary(gaps),
        longest_gaps=count,
        fraction_in_longest_gaps=sum(sorted(gaps)[-count:]) / sum(gaps),
        sampled_span_s=readings[-1]["at"] - readings[0]["at"],
        notes="Times between postflight samples include waiting, checks and the next launch. GPU and CPU flags can overlap.",
    )


def finish_profiles(ref, packed, source, paired, out, *, timeout):
    """Resume only a pending probe after the idle gate expired. Never retry or replace a pair."""
    require(timeout > 0, "positive time allowance required")
    paired, source, out = map(lambda x: Path(x).resolve(), (paired, source, out))
    data = read(paired / "result.json")
    plan = read(paired / "plan.json")
    require(
        plan["profile"]
        and not data["complete"]
        and data["issue"] == "Blocked: diagnostic expired before the host was idle",
        "only an idle timeout may be resumed",
    )
    summary_data, rows = verify_scores(ref, packed, source, paired)
    seeds = [r["seed"] for r in rows[:3]]
    done = [r["seed"] for r in data["profiles"]]
    require(
        done == seeds[: len(done)] and len(done) < len(seeds), "no outstanding profiles or incorrect order"
    )
    pending = seeds[len(done) :]
    require(
        all(not (paired / f"queue-{seed}").exists() for seed in pending),
        "refusing to replace an attempted probe",
    )
    frozen = verify_manifest(ref, full=True)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    seal(
        out / "continuation.json",
        dict(
            engine=source_check(),
            original_result=summary_data["outcome"],
            planned=seeds,
            pending=pending,
            timeout_s=timeout,
            eligible=False,
        ),
    )
    seal(out / "scorers.json", summary_data)
    export_table(out / "scores.csv", rows)
    deadline = time.monotonic() + timeout
    samples = []
    results = list(data["profiles"])
    failure = None
    try:
        with lock(MACHINE):
            build_queue_profile(frozen, out)
            binary = out / "instrumented/probe"
            seal(out / "binary.json", dict(sha256=sha(binary)))
            for seed in pending:
                wait_for_idle(out, deadline, samples)
                src = source / str(seed)
                verify_manifest(ref)
                require(
                    sha(binary) == read(out / "binary.json")["sha256"]
                    and policy(src / "net.mpw") == next(r["policy"] for r in rows if r["seed"] == seed),
                    "probe or policy changed",
                )
                seal(
                    paired / f"profile-{seed}-started.json",
                    dict(folder=str(out), seed=seed, at=time.time()),
                )
                report = queue_profile(frozen, out, src, seed)
                work = lane_workload(src / "episodes.csv.gz")
                require(all(work[k] == report[k] for k in ("active", "padded")), "padded lanes differ")
                for arm in ("clean", "trace"):
                    audit_games(out / f"queue-{seed}" / (arm + ".csv.gz"), src / "episodes.csv.gz")
                results.append(report)
                atomic(out / "progress.json", dict(profiles=results))
            verify_manifest(ref, full=True)
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        completed = failure is None and len(results) == len(seeds)
        content = dict(
            complete=completed,
            profiles=results,
            eligible=False,
            issue=failure,
            method="Instrumented stage proportions applied to same-policy clean queue duration",
        )
        if completed:
            content["estimates_ms"] = {
                k: median(r["estimated_components_ms"][k] for r in results)
                for k in results[0]["estimated_components_ms"]
            }
        seal(out / "resources.json", samples)
        seal(out / "result.json", content)
    return content
