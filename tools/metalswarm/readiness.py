"""Read-only handoff checks and a retrospective of the four archived scoring studies.

An idle observation is momentary. It cannot reserve a future window or attest to
any third-party benchmark. No PID discovery, process control or workload starts.
"""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

from .common import BUILDER, MACHINE, MEASURING, Blocked, lock, read, require, sha
from .monitor import problems, sample


def check_window(root, *, wait=0):
    """Look for a pair of consecutive good samples under the three local locks."""
    require(type(wait) is int and 0 <= wait <= 3600, "wait must be between 0 and 3600 seconds")
    root = Path(root).expanduser().resolve()
    disk = next(d for d in (root, *root.parents) if d.is_dir())
    start = time.monotonic()
    until = start + wait
    attempts = 0
    missed = Counter()
    while True:
        attempts += 1
        rows = []
        reasons = []
        try:
            with lock(MACHINE), lock(MEASURING), lock(BUILDER):
                for _ in range(2):
                    row = sample(disk, 0.35)
                    rows.append(row)
                    reasons = problems(row, timing=True)
                    if reasons:
                        break
        except Blocked as exc:
            reasons = [str(exc)]
        if reasons:
            missed.update({issue.split(" occupancy")[0] for issue in reasons})
        now = time.monotonic()
        if not reasons or now >= until:
            return dict(
                quiet=len(rows) == 2 and not reasons,
                attempts=attempts,
                elapsed_s=round(now - start, 3),
                latest=rows,
                issues=reasons,
                blocked_attempts=dict(missed),
                note="Point-in-time assessment only. Locks released. External work may change at any time.",
            )
        time.sleep(min(3, until - now))


def split_windows(samples, launches):
    """Align exactly one unfiltered preflight and postflight with each CPU clock."""
    require(samples and launches, "empty readiness series")
    pending = []
    out = []
    last = 0
    for obs in samples:
        require(obs["at"] > last, "resource timestamps must increase")
        last = obs["at"]
        reasons = problems(obs, timing=True)
        if "step" not in obs:
            require("seed" not in obs and reasons == obs["issues"], "preflight finding changed")
            pending.append(obs)
            continue
        require(len(out) < len(launches), "extra postflight record")
        slot = launches[len(out)]
        require(
            slot["seed"] == obs["seed"]
            and slot["arm"] == obs["step"]
            and len(pending) >= 2
            and not any(row["issues"] for row in pending[-2:]),
            "CPU launch lacks a consecutive quiet window",
        )
        counts = Counter()
        for row in pending:
            if row["issues"]:
                cpu = any(flag.startswith("cpu ") for flag in row["issues"])
                gpu = any(flag.startswith("gpu") for flag in row["issues"])
                counts["both" if cpu and gpu else "cpu" if cpu else "gpu" if gpu else "other"] += 1
                if any(row.get(k) is None for k in ("cpu", "gpu", "gpu_before")):
                    counts["missing"] += 1
        before = pending[-1]
        out.append(
            dict(
                index=slot["index"],
                series=slot["series"],
                seed=slot["seed"],
                arm=slot["arm"],
                clock_ns=slot["clock_ns"],
                preflight_count=len(pending),
                blocked=sum(bool(r["issues"]) for r in pending),
                blocked_cpu_only=counts["cpu"],
                blocked_gpu_only=counts["gpu"],
                blocked_both=counts["both"],
                blocked_other=counts["other"],
                missing_occupancy=counts["missing"],
                preflight_span_s=round(before["at"] - pending[0]["at"], 6),
                pre_cpu=before["cpu"],
                pre_gpu=before["gpu"],
                post_cpu=obs["cpu"],
                post_gpu=obs["gpu"],
                available_mb=before["available_mb"],
                disk_gb=before["disk_gb"],
                thermal=before["thermal"],
                post_warning=bool(reasons),
                post_issues=" | ".join(reasons),
            )
        )
        pending = []
    require(not pending and len(out) == len(launches), "unmatched preflight or launch")
    return out


def totals(rows, readings):
    counts = {
        k: sum(r[k] for r in rows)
        for k in (
            "preflight_count",
            "blocked",
            "blocked_cpu_only",
            "blocked_gpu_only",
            "blocked_both",
            "blocked_other",
            "missing_occupancy",
            "post_warning",
        )
    }
    require(
        counts["blocked"] == sum(counts[k] for k in counts if k.startswith("blocked_")),
        "overlapping processor counts",
    )
    return counts | dict(
        clocks=len(rows),
        samples=len(readings),
        first_two_clear=sum(r["preflight_count"] == 2 for r in rows),
        thermal=dict(Counter(r["thermal"] for r in readings)),
        min_available_mb=min(r["available_mb"] for r in readings),
        min_disk_gb=min(r["disk_gb"] for r in readings),
        observed_swapouts=sum(r["swapout_delta"] or 0 for r in readings),
        missing_swap_delta=sum(r["swapout_delta"] is None for r in readings),
        missing_pressure=sum(r.get("pressure") is None for r in readings),
        longest_preflight_span_s=max(r["preflight_span_s"] for r in rows),
        max_blocked_before_one_launch=max(r["blocked"] for r in rows),
        post_missing_cpu=sum(r["post_cpu"] is None for r in rows),
    )


def replay_windows(records, launches):
    root = Path(records)
    all_rows = []
    all_samples = []
    groups = {}
    for label in ("scorers", "attribution", "width", "joint"):
        folder = root / ("repaired-" + ("timing" if label == "scorers" else label))
        signals = folder / "resources.json"
        samples = read(signals)
        slots = [r for r in launches if r["series"] == label]
        rows = split_windows(samples, slots)
        groups[label] = totals(rows, samples) | dict(signals_sha256=sha(signals))
        all_rows.extend(rows)
        all_samples.extend(samples)
    require([r["index"] for r in all_rows] == list(range(1, 157)), "wrong CPU launch order")
    return dict(
        eligible=False,
        kind="Recorded machine conditions around CPU scoring. No timing exclusions.",
        scope="Preflight spans run from first to last sample for a launch. No attribution to other processes or unobserved intervals.",
        training_launches=0,
        groups=groups,
        combined=totals(all_rows, all_samples),
    ), all_rows
