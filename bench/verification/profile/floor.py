"""Empirical CPU floor for the selected scorer. No training or seed selection."""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import sys
from pathlib import Path
from statistics import median

from build_profile import replace

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from oracle import ROOT, XP, dump, evaluate, require, sha
from run import RECORD

SEEDS = range(265001, 265011)
REPEATS = 32
N = 10
MATH = ["exp", "sinf", "cosf"]


def build(directory: Path, production: Path):
    directory.mkdir(exist_ok=False, parents=True)
    profile = SRC / "profile"
    worker = (SRC / "worker.c").read_text()
    worker = replace(
        worker,
        '#include "eval_protocol.h"',
        '''#include "cost.h"
Cost cost;
#include "eval_protocol.h"''',
    )
    worker = replace(
        worker, "    Row rows[GAMES];", "    Row rows[GAMES];\n    Cost data[32];"
    )
    worker = replace(
        worker,
        "    while (left) {",
        """    uint64_t start=wall_tick(), cpu=cpu_tick();
    while (left) {
        cost.slots+=LANES;""",
    )
    worker = replace(
        worker,
        "            steps[i] = 0;",
        """            cost.live+=steps[i];
            steps[i] = 0;""",
    )
    worker = replace(
        worker,
        "    close_scorer(&net);",
        """    cost.cpu=cpu_tick()-cpu;
    cost.wall=wall_tick()-start;
#ifdef MATH_TRACE
    run_exp();
    finish_trig();
#endif
    close_scorer(&net);""",
    )
    worker = replace(
        worker,
        "if (!pid) _exit(work(s, argv[1], seed));",
        """if (!pid) {
            int result=work(s, argv[1], seed);
            s->data[i]=cost;
            _exit(result);
        }""",
    )
    worker = replace(
        worker,
        "    munmap(s, sizeof(*s));",
        r"""    for(int i=0;i<count;i++) {
        const Cost* v = &s->data[i];
        fprintf(stderr,"%llu %llu %llu %llu",v->wall,v->cpu,v->live,v->slots);
        for(int j=0; j<3; ++j)
            fprintf(stderr," %llu %llu %llu %llu",v->calls[j],v->samples[j],v->ticks[j],v->control[j]);
        fputc('\n',stderr);
    }
    munmap(s,sizeof(*s));""",
    )
    (directory / "worker.c").write_text(worker)
    flags = [
        "cc",
        "-std=c11",
        "-O2",
        "-Wall",
        "-Wextra",
        *[
            "-I" + str(x)
            for x in (
                profile,
                directory,
                SRC,
                XP / "reference",
                XP / "eval",
                ROOT / "runtime",
            )
        ],
    ]
    policy = [
        XP / f"build/{s}.o"
        for s in ("eval_policy", "eval_policy_mpw", "eval_policy_puffer")
    ]
    subprocess.run(
        [
            *flags,
            directory / "worker.c",
            production.parent / "frozen.o",
            XP / "build/breakout_ref_fma.o",
            *policy,
            "-lm",
            "-o",
            directory / "cost",
        ],
        check=True,
    )
    # Tap the scalar calls in scratch copies. Never change the reference or
    # the scored policy. These measurement builds do not supply outcome timing.
    protocol = (XP / "eval/eval_protocol.h").read_text()
    (directory / "eval_protocol.h").write_text(
        replace(protocol, "= exp((double)", "= tap_exp((double)")
    )
    source = (XP / "reference/breakout_ref.c").read_text()
    for f in MATH[1:]:
        source = replace(source, f"return {f}(x);", f"return tap_{f}(x);")
    (directory / "breakout_ref.c").write_text(
        '#define _DARWIN_C_SOURCE\n#define MATH_ENV\n#include "cost.h"\n' + source
    )
    flags.append("-DMATH_TRACE")
    subprocess.run(
        [
            *flags,
            "-Wno-unused-function",
            "-Wno-unknown-pragmas",
            "-Dpuf_log=bref_upstream_puf_log",
            *["-I" + str(XP / f"reference/{i}") for i in ("shim", "pufferlib/src")],
            "-I" + str(XP / "build"),
            "-ffp-contract=fast",
            "-c",
            directory / "breakout_ref.c",
            "-o",
            directory / "trig.o",
        ],
        check=True,
    )
    subprocess.run(
        [
            *flags,
            directory / "worker.c",
            production.parent / "frozen.o",
            directory / "trig.o",
            *policy,
            "-lm",
            "-o",
            directory / "math",
        ],
        check=True,
    )


def sample(exe, base, seed):
    dest = exe.parent / f"{seed}-{exe.name}.csv.gz"
    require(not dest.exists(), "output already present")
    spec = "mpw:" + str((base / str(seed) / "net.mpw").resolve())
    with subprocess.Popen(
        [exe, spec, str(7_000_000 + seed), str(N), "--require-frozen"],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as proc:
        buf, err = proc.communicate(timeout=1500)
    require(proc.returncode == 0, "measurement error " + err.decode()[-512:])
    rows = [(i, 0, s, f, d, t) for i, s, f, d, t in RECORD.iter_unpack(buf)]
    stats = evaluate.summarize(rows, 1024)
    dest.write_bytes(gzip.compress(evaluate.encode(rows), mtime=0))
    require(
        dest.read_bytes() == (base / "oracle" / f"{seed}.csv.gz").read_bytes(),
        "different episodes",
    )
    workers = []
    for line in err.decode().splitlines():
        wall, cpu, live, slots, *values = map(int, line.split())
        require(
            0 < live <= slots and 0 < cpu and 0 < wall, "invalid worker timer or count"
        )
        row = dict(live=live, slots=slots, wall_ns=wall, cpu_ns=cpu)
        for j, fn in enumerate(MATH):
            calls, samples, ticks, control = values[4 * j : 4 * j + 4]
            if exe.name == "math":
                if j == 0:
                    require(calls == 3 * live, "wrong sampling count")
                require(samples > 0 and ticks > control >= 0, "invalid scalar probe")
                row[fn] = dict(
                    calls=calls, samples=samples, ticks=ticks, control=control
                )
        workers.append(row)
    require(
        len(workers) == N and sum(r["live"] for r in workers) == stats["decisions"],
        "coverage",
    )
    dump(
        dest.with_suffix(".json"),
        dict(seed=seed, probe=exe.name, sha256=sha(dest), workers=workers, **stats),
    )


def report(folder):
    def read(seed, kind):
        return json.loads((folder / f"{seed}-{kind}.csv.json").read_text())

    rows = [read(s, "cost") for s in SEEDS]
    load = median(a["decisions"] for a in rows)
    best = {}
    for c in ("wall", "cpu"):
        for count in ("live", "slots"):
            us = [
                (w[c + "_ns"] / w[count], a["seed"], i)
                for a in rows
                for i, w in enumerate(a["workers"])
            ]
            ns, seed, index = min(us)
            best[c + "_" + count] = dict(
                seed=seed, worker=index, ns=ns, ms=load * ns / N / 1e6
            )
    # Use the worker with the lowest unpadded thread cost per lane and the
    # smallest same-machine scalar replay cost. Keep each operation separate.
    experiments = [read(s, "math") for s in SEEDS]
    math = {}
    for op in MATH:
        records = [w[op] for a in experiments for w in a["workers"]]
        ns = [(r["ticks"] - r["control"]) / (REPEATS * r["samples"]) for r in records]
        per_live = sum(x["calls"] for x in records) / sum(
            a["decisions"] for a in experiments
        )
        math[op] = dict(
            calls=sum(r["calls"] for r in records),
            samples=sum(r["samples"] for r in records),
            per_live=per_live,
            ns_min=min(ns),
            ns_median=median(ns),
            ms_min=load * min(ns) * per_live / N / 1e6,
            ms_median=load * median(ns) * per_live / N / 1e6,
        )
    return dict(decisions=load, cores=N, best=best, math=math)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--build", type=Path)
    p.add_argument("--measure", type=Path)
    args = p.parse_args()
    directory = args.folder.resolve()
    if args.build:
        build(directory, args.build.resolve())
    else:
        if args.measure:
            for seed in SEEDS:
                for kind in ["cost", "math"] if seed % 2 else ["math", "cost"]:
                    sample(directory / kind, args.measure.resolve(), seed)
        print(json.dumps(report(directory), indent=2))
