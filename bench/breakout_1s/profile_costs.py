"""Add measurement probes to an isolated snapshot. Never time a pass with this build."""

import argparse
import json
import os
import shlex
import subprocess
import tempfile
import time
from pathlib import Path

BASE = "9157826d498b725ca6e1147bb1d4db0a327d7f8f"


def instrument(folder):
    def replace(file, pattern, change):
        f = folder / "src" / file
        data = f.read_text()
        if data.count(pattern) != 1:
            raise ValueError(f"{file}: ambiguous anchor {pattern!r}")
        f.write_text(data.replace(pattern, change))

    def mark(file, anchor, name):
        replace(file, anchor, f'br_mark("{name}");\n        {anchor}')

    header = folder / "src/metal_ctx.hpp"
    header.write_text(
        header.read_text()
        + r"""
#include <time.h>
inline double br_time() { return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) * 1e-9; }
inline void br_mark(const char* name) { std::fprintf(stderr, "BR_POINT %s %.9f\n", name, br_time()); }
"""
    )
    mark("main.mm", "mp::EngineConfig cfg{};\n    bool test_grad", "entry")
    mark("main.mm", "mp::MetalCtx ctx;\n    if (!ctx.init(compile_only))", "parsed")
    mark("main.mm", 'std::string cpu_brand = sysctl_str("machdep.cpu.brand_string");', "pipelines")
    mark("main.mm", "mp::TrainResult res = mp::run_ppo_training(ctx, cfg);", "ppo")
    mark("main.mm", "const auto& m = res.final_metrics;", "returned")
    # The Metal context is defined before the br_mark definition.
    replace(
        "metal_ctx.hpp",
        "shader_dir = locate_shader_dir();",
        'std::fprintf(stderr, "BR_POINT device %.9f\\n", clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW)*1e-9);\n        shader_dir = locate_shader_dir();',
    )
    replace(
        "metal_ctx.hpp",
        "const bool use_pso_cache =",
        'std::fprintf(stderr, "BR_POINT shaders %.9f\\n", clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW)*1e-9);\n        const bool use_pso_cache =',
    )
    mark("ppo.mm", "// 1. Initialize Learner PufferNet", "env_loaded")
    mark("ppo.mm", "// 2. Register and finalize Static Contiguous Rollout Arenas:", "network")
    mark("ppo.mm", "const size_t step_obs_bytes", "buffers")
    mark("ppo.mm", "// 3. Startup initialization", "specialization")
    mark("ppo.mm", "const double t_global_start = now_sec();", "start")
    replace(
        "ppo.mm",
        "const double t_global_start = now_sec();",
        """const double t_global_start = now_sec();
    double br_wait=0, br_submit=0, br_log=0, br_roll=0, br_gae=0, br_train=0, br_sync=0;
    double br_drain=0, br_other=0, br_first=0, br_open=0;""",
    )
    replace("ppo.mm", "FILE* log_fp = nullptr;", "double br_lo = br_time(); FILE* log_fp = nullptr;")
    replace("ppo.mm", "auto compute_iter_lr =", "br_open=br_time()-br_lo; auto compute_iter_lr =")
    replace(
        "ppo.mm",
        "IterBatchStats bs = drain_episode_stats(ring_end);",
        "double br_dr=br_time(); IterBatchStats bs = drain_episode_stats(ring_end); br_drain+=br_time()-br_dr;",
    )
    replace(
        "ppo.mm",
        "m.elapsed_sec    = now_sec() - t_global_start;",
        """m.elapsed_sec    = now_sec() - t_global_start;
        if (finished_it==0) br_first=m.elapsed_sec;
        br_roll+=r_ms; br_gae+=g_ms; br_train+=t_ms; br_sync+=s_ms;""",
    )
    replace("ppo.mm", "        if (log_fp) {", "        double br_l0=br_time(); if (log_fp) {")
    replace(
        "ppo.mm",
        "if (ep_ring_count >= 16 &&",
        """double br_l1=br_time();
        if (!is_last) br_log+=br_l1-br_l0;
        if (ep_ring_count >= 16 &&""",
    )
    replace(
        "ppo.mm",
        "    };\n\n    // --save-every:",
        "        if (!is_last) br_other+=br_time()-br_l1;\n    };\n\n    // --save-every:",
    )
    replace(
        "ppo.mm",
        "wait_share_committed(prev_after_v);\n            [prevTrain waitUntilCompleted];",
        "double br_w=br_time(); wait_share_committed(prev_after_v);\n            [prevTrain waitUntilCompleted]; br_wait+=br_time()-br_w;",
    )
    replace("ppo.mm", "if (measure_split) {", "double br_sub=br_time(); if (measure_split) {")
    replace(
        "ppo.mm",
        "inflight_after_v = cur_after_v;",
        "br_submit+=br_time()-br_sub; inflight_after_v = cur_after_v;",
    )
    replace(
        "ppo.mm",
        "result.final_metrics = m;",
        r"""
    std::fprintf(stderr,"BR_STATS clock=%.6f first=%.6f submit=%.6f wait=%.6f drain=%.6f log_open=%.6f logging=%.6f dashboard=%.6f rollout=%.6f gae=%.6f train=%.6f sync=%.6f\n",
        1000*m.elapsed_sec,1000*br_first,1000*br_submit,1000*br_wait,1000*br_drain,1000*br_open,1000*br_log,1000*br_other,br_roll,br_gae,br_train,br_sync);
    result.final_metrics = m;""",
    )


def build(root, revision):
    root.mkdir()
    src = root / "engine.tar"
    subprocess.run(
        ["git", "archive", "-o", src, revision, "src", "shaders", "envs", "runtime", "examples", "Makefile"],
        check=True,
    )
    subprocess.run(["tar", "-xf", src], cwd=root, check=True)
    src.unlink()
    instrument(root)
    subprocess.run(["make", "-j4", "metalpuffer"], cwd=root, check=True)


def diagnose(folder, flags, seed, cache):
    env = {k: v for k, v in os.environ.items() if not k.startswith("MP_")}
    if "MP_CPU_SHARE" in os.environ:
        env["MP_CPU_SHARE"] = os.environ["MP_CPU_SHARE"]
    if not cache:
        env["MP_NO_PSO_CACHE"] = "1"
    cmd = ["caffeinate", "-i", "-s", "./metalpuffer", *flags, "--seed", str(seed), "--log", "probe.jsonl"]
    t0 = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
    p = subprocess.run(cmd, cwd=folder, env=env, check=True, capture_output=True, text=True, timeout=180)
    t1 = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
    marks = {"launch": t0}
    values = {}
    for line in p.stderr.splitlines():
        if line.startswith("BR_POINT"):
            _, role, t = line.split()
            marks[role] = float(t)
        if line.startswith("BR_STATS"):
            values = {k: float(v) for k, v in (kv.split("=") for kv in line.split()[1:])}
    if "NaNs=NO" not in p.stdout or "FlashPPO minibatch" not in p.stdout or not values:
        raise ValueError("diagnostic run missing FlashPPO or nonfinite")
    keys = list(marks)
    parts = {b: round((marks[b] - marks[a]) * 1000, 6) for a, b in zip(keys, keys[1:]) if b != "returned"}
    parts.update(values)
    parts.update(
        teardown=round((t1 - marks["start"]) * 1000 - values["clock"], 6), process=round((t1 - t0) * 1000, 6)
    )
    with (folder / "probe.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    return dict(
        seed=seed,
        cache="normal" if cache else "disabled",
        milliseconds=parts,
        iters=len(rows),
        steps=rows[-1]["steps"],
        sps=rows[-1]["sps"],
        final_return=rows[-1]["ep_return"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--revision", default=BASE)
    parser.add_argument("--flags", required=True)
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "engine"
        build(folder, args.revision)
        flags = shlex.split(args.flags)
        runs = [
            diagnose(folder, flags, n, cache) for n in range(42, 42 + args.samples) for cache in (False, True)
        ]
    with args.output.open("x") as f:
        json.dump(
            dict(revision=args.revision, flags=flags, cpu_share=os.getenv("MP_CPU_SHARE", "auto"), runs=runs),
            f,
            indent=2,
        )
        f.write("\n")
    print(runs[-1])


if __name__ == "__main__":
    main()
