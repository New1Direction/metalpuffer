#!/usr/bin/env python3
"""Run learning-twin cohorts and keep every result.

  cohort.py run SPEC [--jobs N]    run what is missing from SPEC's result file
  cohort.py table SPEC             summarize against the spec's first arm
  cohort.py curves SPEC [--jobs N] log training return for 12 seeds of the first arm

A spec is JSON: {"name", "question", "seeds": [first, count], "arms": {arm: {key: value}}}.
Results go to twin/results/<name>.jsonl, one line per run, appended as they
finish. Nothing is retried, replaced or dropped. A line records the twin's
source hash, and a changed source refuses to append to an old file.

Twin runs count decisions. Their host times say nothing about an M4.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import statistics as st
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TWIN = HERE.parent / "build/twin"
RESULTS = HERE / "results"
SOURCES = [HERE / "twin.cpp", HERE / "fast_env.c", HERE / "build.sh"]
sys.path.insert(0, str(ROOT / "bench/cross-platform"))
from analysis import stats  # noqa: E402

TARGET = 700.0


def source_hash() -> str:
    h = hashlib.sha256()
    for p in SOURCES:
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def load(name: str) -> list[dict]:
    path = RESULTS / f"{name}.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def run(spec: dict, jobs: int) -> None:
    done, version = load(spec["name"]), source_hash()
    if any(r["source"] != version for r in done):
        raise SystemExit("the twin changed since this cohort started: use a new name")
    have = {(r["arm"], r["seed"]) for r in done}
    first, count = spec["seeds"]
    todo = [(arm, s) for s in range(first, first + count) for arm in spec["arms"] if (arm, s) not in have]
    RESULTS.mkdir(exist_ok=True)

    def one(job):
        arm, seed = job
        cmd = [str(TWIN), "train", f"seed={seed}"] + [f"{k}={v}" for k, v in spec["arms"][arm].items()]
        out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if out.returncode:
            raise RuntimeError(f"{arm} seed {seed}: {out.stderr.strip()[-300:]}")
        return {"arm": arm, "source": version, **json.loads(out.stdout)}

    with (RESULTS / f"{spec['name']}.jsonl").open("a") as f, concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        for row in pool.map(one, todo):
            f.write(json.dumps(row) + "\n")
            f.flush()


def curves(spec: dict, jobs: int) -> None:
    """Training logs without a final score, every fourth rollout. For the dashboard."""
    arm = next(iter(spec["arms"].values()))
    first = spec["seeds"][0]

    def one(seed):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "log"
            subprocess.run([str(TWIN), "train", f"seed={seed}", "games=0", "log_every=4", f"log={log}"]
                           + [f"{k}={v}" for k, v in arm.items()], cwd=ROOT, check=True, capture_output=True)
            return {"seed": seed, "source": source_hash(), "log": [json.loads(x) for x in log.read_text().splitlines()]}

    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        rows = list(pool.map(one, range(first, first + 12)))
    (RESULTS / "curves.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def summarize(rows: list[dict], arms) -> list[dict]:
    """One dict per arm. A nonfinite run scores zero and counts as a miss."""
    by = {a: {r["seed"]: 0.0 if r["score"] is None else r["score"] for r in rows if r["arm"] == a} for a in arms}
    base, out = by[next(iter(arms))], []
    for a in arms:
        v = list(by[a].values())
        if not v:
            continue
        hits = sum(x >= TARGET for x in v)
        seeds = sorted(set(base) & set(by[a]))
        d = [by[a][s] - base[s] for s in seeds]
        rng = random.Random(20261224)
        boot = sorted(st.fmean(rng.choices(d, k=len(d))) for _ in range(4000))
        out.append(dict(arm=a, n=len(v), decisions=next(r["decisions"] for r in rows if r["arm"] == a),
                        mean=st.fmean(v), median=st.median(v), sd=st.stdev(v) if len(v) > 1 else 0.0, low=min(v), hits=hits,
                        wilson=stats.wilson_ci(hits, len(v)), diff=st.fmean(d), diff_ci=(boot[99], boot[3899]),
                        nonfinite=sum(r["nonfinite"] for r in rows if r["arm"] == a)))
    return out


def table(spec: dict) -> str:
    lines = ["| Arm | Runs | Decisions | Mean | Median | Lowest | At 700 | Wilson 95% | Mean minus first arm [95% CI] |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summarize(load(spec["name"]), spec["arms"]):
        ci = f"{r['diff']:+.1f} [{r['diff_ci'][0]:+.1f}, {r['diff_ci'][1]:+.1f}]"
        lines.append(f"| {r['arm']} | {r['n']} | {r['decisions']:,} | {r['mean']:.1f} | {r['median']:.1f} | {r['low']:.1f} | "
                     f"{r['hits']}/{r['n']} | {r['wilson'][0]:.0%} to {r['wilson'][1]:.0%} | {ci} |")
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("run", "table", "curves"))
    p.add_argument("spec", type=Path)
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    a = p.parse_args()
    the_spec = json.loads(a.spec.read_text())
    if a.cmd == "run":
        run(the_spec, a.jobs)
    if a.cmd == "curves":
        curves(the_spec, a.jobs)
    else:
        print(table(the_spec))
