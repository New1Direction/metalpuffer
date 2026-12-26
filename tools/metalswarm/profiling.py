"""Diagnostic builds remain separate from the timed release and its immutable judge."""

from __future__ import annotations

import re
import statistics
import time
from pathlib import Path

from .bench import original_command
from .common import (
    BUILDER,
    HERE,
    MACHINE,
    PIN,
    clean_env,
    git,
    lock,
    read,
    require,
    run,
    seal,
)
from .recipes import BASE
from .validate import policy, training
from .workspace import discard_tree, worktree


def mark(tree):
    # The same monotonic clock used by the published parent, recorded in a profiling build only.
    file = tree / "src/ppo.mm"
    src = file.read_text()
    replacements = [
        ("#include <chrono>", "#include <chrono>\n#include <mach/mach_time.h>"),
        (
            "const double t_global_start = now_sec();",
            "const double t_global_start = now_sec();\n"
            "    const auto ms_ticks = mach_absolute_time();\n"
            "    mach_timebase_info_data_t ms_base{};\n"
            "    mach_timebase_info(&ms_base);\n"
            "    const auto ms_start = (static_cast<unsigned __int128>(ms_ticks) * ms_base.numer) / ms_base.denom;",
        ),
        (
            "    if (!cfg.save_path.empty()) {\n        for (uint32_t p = 0;",
            "    const double ms_ck = now_sec();\n    if (!cfg.save_path.empty()) {\n        for (uint32_t p = 0;",
        ),
        (
            "    if (!cfg.export_infer_path.empty()) {\n        for (uint32_t p = 0;",
            "    const double ms_export = now_sec();\n    if (!cfg.export_infer_path.empty()) {\n        for (uint32_t p = 0;",
        ),
        (
            "    result.final_metrics = m;",
            '    std::fprintf(stderr,"[ms-stage] %lld %.9f %.9f\\n", '
            "(long long)ms_start, "
            "(ms_export-ms_ck)*1000, (now_sec()-ms_export)*1000);\n    result.final_metrics = m;",
        ),
    ]
    for key, value in replacements:
        require(src.count(key) == 1, "profiler marker moved: " + key[:39])
        src = src.replace(key, value)
    file.write_text(src)


def build_queue_profile(reference, folder):
    with lock(BUILDER, wait=True) as h:
        run(
            ["python3", HERE / "profile/build_profile.py", folder / "instrumented"],
            reference,
            folder / "instrument.log",
            pass_fds=(h.fileno(),),
        )


def queue_profile(reference, folder, trial, seed):
    out = folder / f"queue-{seed}"
    run(
        ["python3", HERE / "profile/queue_profile.py", folder / "instrumented" / "probe", trial, seed, out],
        reference,
        folder / f"probe-{seed}.log",
    )
    raw = read(out / "profile.json")
    result = raw["partition"]
    workers = raw["trace"]["workers"]
    require(len(workers) == 10 and sum(w["groups"] for w in workers) == 256, "worker coverage")
    return dict(
        seed=seed,
        active=result["decisions"],
        padded=result["padded"],
        inactive_percent=100 * (1 - result["decisions"] / result["padded"]),
        instrumented_tail_ms=(max(w["stop"] for w in workers) - min(w["stop"] for w in workers)) / 1e6,
        estimated_components_ms={k: v / 1e6 for k, v in result["timing"].items()},
        queue_ms=raw["clean"]["total"] / 1e6,
    )


def stage_profile(j, reference, baseline_rows):
    require(len(baseline_rows) >= 3, "need three baseline runs")
    base = j.root / "profiles" / str(time.time_ns())
    base.mkdir(parents=True)
    tree = worktree(
        j.root / "trees" / ("profile-" + str(time.time_ns())),
        PIN,
        "metalswarm/" + j.get("run_id") + "/profile-" + str(time.time_ns()),
    )
    from .trials import available

    require(
        time.get_clock_info("monotonic").implementation == "mach_absolute_time()",
        "profiling requires the same Apple host clock as Python",
    )
    report = []
    with lock(MACHINE):
        available(j, timed=False)
        build_queue_profile(reference, base)
        mark(tree)
        git(tree, "add", "--", "src/ppo.mm")
        git(tree, "commit", "-q", "-m", "Instrument startup, checkpoint and export outside timed builds")
        seal(base / "profile.patch", git(tree, "format-patch", "-1", "--stdout", binary=True))
        with lock(BUILDER, wait=True) as h:
            run(["make", "-j2", "metalpuffer"], tree, base / "native.log", pass_fds=(h.fileno(),))
        for num, row in enumerate(baseline_rows[:3]):
            seed = row["seed"]
            available(j, timed=True)
            cpu = queue_profile(reference, base, Path(row["folder"]) / "trial", seed)
            dest = base / f"native-{seed}"
            dest.mkdir()
            launch = original_command(reference, tree, seed, dest, BASE)
            args = launch["argv"]
            env = clean_env() | {"MP_CPU_SHARE": "0", "MP_ROLLOUT_PATH": "mega", "MP_NO_PSO_CACHE": "1"}
            available(j, timed=True)
            t = time.monotonic_ns()
            run(args, tree, dest / "parent.log", env=env)
            match = re.search(r"\[ms-stage\] (\d+) ([0-9.]+) ([0-9.]+)", (dest / "parent.log").read_text())
            require(match and policy(dest / "net.mpw") == row["policy"], "profiling changed policy")
            startup = (int(match[1]) - t) / 1e6
            require(0 < startup < 60000, "profiling clocks differ")
            report.append(
                cpu
                | dict(
                    startup_ms=startup,
                    checkpoint_ms=float(match[2]),
                    export_ms=float(match[3]),
                    **training(dest / "train.jsonl"),
                )
            )
        dest = base / "kernels"
        dest.mkdir()
        launch = original_command(reference, tree, baseline_rows[0]["seed"], dest, BASE)
        available(j, timed=True)
        run(launch["argv"], tree, dest / "kernels.log", env=env | {"MP_PROFILE_KERNELS": "1"})
        data = (dest / "kernels.log").read_text()
        breakdown = re.findall(r"^\[profile\]\s{2,}(\S+)\s+([0-9.]+) ms/iter", data, re.M)
        lines = [x for x in data.splitlines() if x.startswith("[profile]")]
    discard_tree(j.root, tree)
    fields = (
        "startup_ms",
        "checkpoint_ms",
        "export_ms",
        "queue_ms",
        "inactive_percent",
        "instrumented_tail_ms",
    )
    brief = {k: round(statistics.median(r[k] for r in report), 4) for k in fields}
    components = {
        k: statistics.median(r["estimated_components_ms"][k] for r in report)
        for k in report[0]["estimated_components_ms"]
    }
    brief["largest_cpu_ms"] = sorted(components.items(), key=lambda x: -x[1])[:6]
    brief["gpu_ms_per_iter"] = breakdown[:6] or None
    seal(
        base / "profile.json",
        dict(
            samples=report,
            gpu_counters=lines,
            summary=brief,
            disclaimer="Separate instrumentation. CPU substage costs are estimates. No timing credit.",
        ),
    )
    j.set("profile_summary", brief)
    j.set("profile_dir", str(base))
    j.log("profiled", brief)
