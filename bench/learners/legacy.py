"""Fixed-cost release checks on one M4, run serially from the repository root."""

from __future__ import annotations
import argparse, hashlib, json, math, os, random, re, shlex, statistics, subprocess, sys, time
from pathlib import Path
from statistics import median

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "bench/learning"))
import run_one


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def records(out, stage, old=None, pairs=48):
    out.mkdir(exist_ok=False, parents=True)
    g = random.Random(11721)
    jobs = []
    if stage == "baseline":
        jobs = [("C", s, "original") for s in range(263201, 263231)] + [
            (j, i, "original") for i in range(266001, 266011) for j in "AB"
        ]
    else:
        for game, n, base in [
            ("A", pairs, 274000),
            ("B", pairs, 274000),
            ("C", 30, 275000),
        ]:
            arms = ["original", "feature"] * (n // 2)
            g.shuffle(arms)
            for k, arm in enumerate(arms):
                jobs.append(
                    [
                        (game, base + k + 1, arm),
                        (
                            game,
                            base + k + 1,
                            ("original" if arm == "feature" else "feature"),
                        ),
                    ]
                )
        g.shuffle(jobs)
        jobs = sum(jobs, [])
    bins = {"original": (old or ROOT) / "metalpuffer", "feature": ROOT / "metalpuffer"}
    (out / "plan.json").write_text(
        json.dumps(
            dict(
                jobs=jobs,
                hashes={k: digest(v) for k, v in bins.items()},
                commit=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
            ),
            indent=1,
        )
    )
    results = []
    for game, seed, arm in jobs:
        d = (out / f"{game}{seed}-{arm}").resolve()
        binary = bins[arm]
        start = time.monotonic_ns()
        item = dict(game=game, seed=seed, arm=arm)
        try:
            if game == "C":
                import contextlib

                orig = run_one.command

                def recipe(*a):
                    args, env, n = orig(*a)
                    args[0] = str(binary)
                    return args, env, n

                run_one.command = recipe
                try:
                    with (
                        (out / (d.name + ".txt")).open("x") as f,
                        contextlib.redirect_stdout(f),
                    ):
                        run_one.run(seed, d, name="gpu-short")
                finally:
                    run_one.command = orig
                r = json.loads((d / "result.json").read_text())
                item.update(r, rc=0, ret=r["score"], wall=r["launch_to_score_s"])
            else:
                d.mkdir()
                flags = shlex.split(
                    re.search(
                        r"^\s*" + game + r'\) echo "([^"]+)"',
                        (ROOT / "bench/bench.sh").read_text(),
                        re.M,
                    )[1]
                )
                args = flags + ["--seed", str(seed), "--log", str(d / "train.jsonl")]
                env = {
                    k: v
                    for k, v in os.environ.items()
                    if not k.startswith(("MP_", "H2H_", "STUDY_", "REPLAY_"))
                }
                env["MP_NO_PSO_CACHE"] = "1"
                with (d / "process.log").open("x") as f:
                    t = time.monotonic_ns()
                    p = subprocess.run(
                        [str(binary), *args],
                        env=env,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        cwd=ROOT,
                        timeout=600,
                    )
                    item.update(
                        rc=p.returncode,
                        wall=(time.monotonic_ns() - t) * 1e-9,
                        flags=args[:-1] + ["train.jsonl"],
                    )
                log = (d / "process.log").read_text()
                train = [
                    json.loads(line)
                    for line in (d / "train.jsonl").read_text().splitlines()
                ]
                assert (
                    "NaNs=NO" in log
                    and p.returncode == 0
                    and all(math.isfinite(v) for r in train for v in r.values())
                )

                def f(k):
                    return float(re.findall(k + r"\s*=\s*([-+.0-9eE]+)", log)[-1])

                item.update(
                    sps=f("Total SPS"),
                    trained=f("Trained SPS"),
                    ret=f("final_ep_return"),
                    steps=train[-1]["steps"],
                    last=train[-1],
                )
            item.update(
                process=(d / "process.log")
                .read_text()
                .replace(str(d), "$OUT")
                .replace(str(ROOT), "$ROOT")
                .splitlines()[-1],
                metrics_sha256=digest(d / "train.jsonl"),
            )
        except Exception as e:
            import traceback

            item["error"] = (
                traceback.format_exc()
                .replace(str(out), "$OUT")
                .replace(str(ROOT), "$ROOT")
            )
        results.append(item)
        with (out / "results.jsonl").open("a") as f:
            print(json.dumps(item, sort_keys=True), file=f)
    for a in ("original", "feature"):
        for game in "ABC":
            x = [
                r
                for r in results
                if r["arm"] == a and r["game"] == game and not r.get("error")
            ]
            if x:
                print(
                    a,
                    game,
                    len(x),
                    *(
                        round(median(r[n] for r in x), 6)
                        for n in ("wall", "sps", "ret")
                    ),
                    statistics.mean(r["ret"] for r in x),
                    sum(r["ret"] >= 700 for r in x),
                )
    if any("error" in x for x in results):
        raise SystemExit("failures retained")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["baseline", "paired"])
    p.add_argument("out", type=Path)
    p.add_argument("--old", type=Path)
    args = p.parse_args()
    if args.stage == "paired" and not args.old:
        p.error("provide the directory with the original binary")
    records(args.out.resolve(), args.stage, args.old.resolve() if args.old else None)
