"""Diagnostic reproduction of the earlier native versus independent eval discrepancy.

Neither training nor the reported benchmark imports or runs this experiment.
See tests/HISTORICAL_EVAL.md for the prior specification.
"""

import argparse
import csv
import gzip
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from common import HERE, RAW, ROOT, XP, dump, read, require, sha
from replay_history import PRIOR

ORIGINAL = XP / "results/evaluator_check/20261216T145025Z-8f293a9/report.json"
REV = "8f293a98a186a2971317e15b433c2a1950ef801d"
PLUGIN = "examples/puffer_breakout.metal"
TRACE = HERE / "native/legacy_eval.inc"
OUT = RAW / "historical_control/protocol"
MODES = ("stock", "sequential", "first", "held", "common")
COLUMNS = "lane episode initial_tick score steps frames truncated end_decision signature".split()


def historical_digest():
    # This diagnostic always builds REV and never the current trainer.
    value = sha(HERE / "historical/stock.metal")
    expected = read(HERE / "manifests/environment.json")["sha256"]["stock_metal"]
    require(value == expected, "different historical plugin snapshot")
    return value


def trials():
    return sorted(read(ORIGINAL)["checks"], key=lambda row: row["run"])


def observer(folder):
    # All modifications are to a disposable copy of an older revision.
    # Copy the same header the archived native comparison compiled.
    for key in ("eval_protocol.h", "eval_policy.h"):
        shutil.copy2(XP / "eval" / key, folder / "src")
    shutil.copy2(TRACE, folder / "src")
    ppo = folder / "src/ppo.mm"
    text = '#include "eval_protocol.h"\n' + ppo.read_text()
    for old, new in [
        (
            "const bool eval_io_private = (cfg.backend == BackendType::GPU) && !step_by_step;",
            "const bool eval_io_private = false;",
        ),
        ("eval_gpu_arena.reg(lp_buf,   {B});", "eval_io_arena.reg(lp_buf,{B,4u});"),
        (
            "    while ((ep_rets.size() < cfg.eval_episodes ||",
            '#include "legacy_eval.inc"\n    while ((ep_rets.size() < cfg.eval_episodes ||',
        ),
    ]:
        require(text.count(old) == 1, "unexpected historical observer context")
        text = text.replace(old, new)
    ppo.write_text(text)
    shader = folder / "shaders/puffernet.metal"
    text = shader.read_text()
    i = text.index("kernel void heads_sample_rollout_f16(")
    j = text.index("kernel void critic_boot_rollout_f16(", i)
    call = "sample_from_head_outputs(head_out, log_std, action_masks, rngs, actions, logprobs, values, val, b, p);"
    require(text[i:j].count(call) == 1, "unexpected historical sampler")
    store = "\n        for (uint i=0; i<3; ++i) logprobs[p.B+3*b+i] = head_out[i];"
    shader.write_text(text[:i] + text[i:j].replace(call, call + store) + text[j:])


def inputs(root):
    return {
        key: sha(root / key)
        for key in ("metalpuffer", "src/ppo.mm", "shaders/puffernet.metal", PLUGIN)
    }


def build(out):
    out.mkdir(parents=True, exist_ok=False)
    stock = out / "stock"
    stock.mkdir()
    with tempfile.TemporaryFile() as src:
        subprocess.run(
            [
                "git",
                "archive",
                REV,
                "Makefile",
                "src",
                "shaders",
                "envs",
                "runtime",
                "examples",
                "assets",
            ],
            cwd=ROOT,
            stdout=src,
            check=True,
        )
        src.seek(0)
        subprocess.run(["tar", "-xf", "-", "-C", stock], stdin=src, check=True)
    require(sha(stock / PLUGIN) == historical_digest(), "changed historical plugin")
    traced = out / "observed"
    shutil.copytree(stock, traced)
    observer(traced)
    report = {
        "historical_control_only": True,
        "revision": REV,
        "original": sha(ORIGINAL),
        "prior": sha(PRIOR / "report.json"),
        "observer": sha(TRACE),
        "protocol": sha(XP / "eval/eval_protocol.h"),
        "compiler": subprocess.check_output(
            ["clang++", "--version"], text=True
        ).splitlines()[:2],
        "command": ["make", "-j4", "metalpuffer"],
    }
    for d in (stock, traced):
        subprocess.run(report["command"], cwd=d, check=True)
        require(not (d / "default.metallib").exists(), "unexpected precompiled program")
        report[d.name] = inputs(d)
    report["same_stock_binary"] = (
        report["stock"]["metalpuffer"]
        == read(ORIGINAL)["binaries"]["metalpuffer_sha256"]
    )
    dump(out / "inputs.json", report)
    print("Built historical stock and diagnostic", report["same_stock_binary"])


def argv(item, mode):
    seq = mode in ("stock", "sequential")
    return [
        "./metalpuffer",
        "--env-metal",
        PLUGIN,
        "--no-tui",
        *item["arch"],
        "--eval",
        "historical.ck",
        "--stochastic",
        "--episodes",
        "12800" if seq else "4096",
        "--num-envs",
        "64" if seq else "4096",
        "--seed",
        "900003",
    ]


def checkpoint(item):
    stem = item["run"] + "-" + Path(item["checkpoint"]).name
    chk = gzip.decompress((RAW / "fixtures" / (stem + ".gz")).read_bytes())
    require(
        hashlib.sha256(chk).hexdigest() == item["sha256"],
        "changed historical checkpoint",
    )
    return stem, chk


def run(src, out):
    out.mkdir(parents=True, exist_ok=False)
    jobs = [
        dict(
            label=item["run"],
            mode=mode,
            checkpoint=item["sha256"],
            args=argv(item, mode),
        )
        for item in trials()
        for mode in MODES
    ]
    setup = read(src / "inputs.json")
    require(
        all(inputs(src / name) == setup[name] for name in ("stock", "observed")),
        "different historical binaries",
    )
    dump(out / "plan.json", dict(inputs=setup, jobs=jobs, diagnostic_only=True))
    status = {}
    for item in trials():
        stem, data = checkpoint(item)
        for mode in MODES:
            print(stem, mode, flush=True)
            key = item["run"] + "-" + mode
            d = src / ("stock" if mode == "stock" else "observed")
            logfile = out / (key + ".txt")
            file = out / (key + ".csv")
            env = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith(("PROBE_", "MP_", "H2H_"))
            }
            if mode != "stock":
                env.update(PROBE_CONDITION=mode, PROBE_CSV=str(file))
            entry = status[key] = {"complete": False}
            weight = d / "historical.ck"
            require(not weight.exists(), "unexpected checkpoint in disposable tree")
            try:
                weight.write_bytes(data)
                with logfile.open("x") as f:
                    result = subprocess.run(
                        argv(item, mode),
                        cwd=d,
                        env=env,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        timeout=1800,
                    )
                entry["exit"] = result.returncode
                require(result.returncode == 0, "historical run failed")
                if mode != "stock":
                    require(
                        "PROBE " + mode + " checks=" in logfile.read_text(),
                        "missing observer results",
                    )
                    packed = out / (key + ".csv.gz")
                    packed.write_bytes(gzip.compress(file.read_bytes(), mtime=0))
                    file.unlink()
                    entry["games_sha256"] = sha(packed)
                entry["complete"] = True
            except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
                entry["reason"] = (
                    str(exc).replace(str(out), "<out>").replace(str(src), "<source>")
                )
            finally:
                weight.unlink(missing_ok=True)
                if logfile.exists():
                    entry["log_sha256"] = sha(logfile)
                dump(out / "completed.json", status)
    dump(out / "summary.json", analyze(out))


def stock_score(text):
    require(
        "gpu, stochastic, fp16, diff=0.00): 12800 episodes" in text,
        "different legacy eval",
    )
    pat = r"return = ([\d.]+) \+/- [\d.]+ +\[min=([\d.]+), max=([\d.]+)\] +\| +mean_len = ([\d.]+)"
    m = re.search(pat, text)
    require(m, "historical readout")
    return dict(
        zip(
            ("score_mean", "score_min", "score_max", "steps_mean"),
            map(float, m.groups()),
            strict=True,
        )
    )


def summary(rows):
    n = len(rows)
    points = [r["score"] for r in rows]
    return dict(
        n=n,
        points=sum(points),
        score_mean=sum(points) / n,
        steps_mean=sum(r["steps"] for r in rows) / n,
        score_min=min(points),
        score_max=max(points),
        truncated=sum(r["truncated"] for r in rows),
    )


def compare(a, b):
    deltas = [x["score"] - y["score"] for x, y in zip(a, b, strict=True)]
    return dict(
        mean=sum(deltas) / len(deltas),
        points=sum(deltas),
        lower=sum(d < 0 for d in deltas),
        higher=sum(d > 0 for d in deltas),
        equal=sum(d == 0 for d in deltas),
        min_delta=min(deltas),
        max_delta=max(deltas),
        same_outcome=sum(
            all(x[k] == y[k] for k in ("score", "steps", "truncated"))
            for x, y in zip(a, b, strict=True)
        ),
    )


def games(file, sequential):
    lanes = 64 if sequential else 4096
    clock = [0] * lanes
    counts = [0] * lanes
    starting = [0] * lanes
    rows = []
    it = csv.DictReader(io.StringIO(gzip.decompress(file.read_bytes()).decode()))
    require(it.fieldnames == COLUMNS, "different game layout")
    for row in it:
        values = {k: int(v, 16 if k == "signature" else 10) for k, v in row.items()}
        i = values["lane"]
        require(
            0 <= i < lanes
            and counts[i] == values["episode"]
            and starting[i] == values["initial_tick"],
            "lane order",
        )
        counts[i] += 1
        clock[i] += values["steps"]
        require(
            clock[i] == values["end_decision"]
            and (not rows or rows[-1]["end_decision"] <= clock[i]),
            "end time",
        )
        starting[i] += 3 * values["steps"] - values["frames"]
        require(
            0 <= starting[i] <= 2
            and 0 <= values["score"] <= 864
            and values["steps"] > 0,
            "game limits",
        )
        require(
            values["truncated"] == 0
            or (values["truncated"] == 1 and not sequential and clock[i] == 36000),
            "truncation",
        )
        rows.append(values)
    require(
        (min(counts) == 200 and max(clock) == rows[-1]["end_decision"])
        if sequential
        else set(counts) == {1},
        "game coverage",
    )
    return rows if sequential else sorted(rows, key=lambda x: x["lane"])


def analyze(folder):
    plan = read(folder / "plan.json")
    inputs = plan["inputs"]
    require(
        plan["diagnostic_only"]
        and inputs["historical_control_only"]
        and inputs["revision"] == REV,
        "historical study",
    )
    for name, source in (
        ("original", ORIGINAL),
        ("prior", PRIOR / "report.json"),
        ("observer", TRACE),
        ("protocol", XP / "eval/eval_protocol.h"),
    ):
        require(inputs[name] == sha(source), "prior input " + name)
    require(
        inputs["observed"][PLUGIN] == inputs["stock"][PLUGIN] == historical_digest(),
        "stock-only diagnostic",
    )
    completed = read(folder / "completed.json")
    require(len(completed) == len(plan["jobs"]) == 10, "coverage")
    summary_report = {"historical_control_only": True, "eligible": False, "trials": {}}
    for j, item in enumerate(trials()):
        stem, _ = checkpoint(item)
        name = item["run"]
        data = {}
        for index, mode in enumerate(MODES):
            key = name + "-" + mode
            spec = plan["jobs"][5 * j + index]
            require(
                spec
                == dict(
                    label=name,
                    mode=mode,
                    checkpoint=item["sha256"],
                    args=argv(item, mode),
                ),
                "scope",
            )
            row = completed[key]
            log = folder / (key + ".txt")
            require(
                row["complete"] and row["exit"] == 0 and row["log_sha256"] == sha(log),
                key,
            )
            if mode == "stock":
                stock = stock_score(log.read_text())
                continue
            file = folder / (key + ".csv.gz")
            require(sha(file) == row["games_sha256"], "historical output integrity")
            data[mode] = games(file, mode == "sequential")
            count, decision = map(
                int,
                re.search(
                    r"PROBE " + mode + r" checks=(\d+) decisions=(\d+)", log.read_text()
                ).groups(),
            )
            require(
                count >= sum(1 - r["truncated"] for r in data[mode])
                and decision == max(r["end_decision"] for r in data[mode]),
                "terminal coverage",
            )
        prior = PRIOR / (stem + ".episodes.csv")
        with prior.open() as f:
            archived = list(csv.DictReader(f))
        require(
            [int(r["env"]) for r in archived] == list(range(4096)), "archived lanes"
        )
        data["archived"] = [
            {k: int(r["native_" + k]) for k in ("score", "steps", "truncated")}
            for r in archived
        ]
        chain = data["sequential"]
        fixed = [r for r in chain if r["episode"] < 200]
        require(len(fixed) == 12800, "fixed per lane")
        first = sorted([r for r in fixed if not r["episode"]], key=lambda x: x["lane"])
        readout = summary(chain[:12800])
        compare_fields = {
            k: (
                float(f"{readout[k]:.1f}")
                if k == "steps_mean"
                else float(f"{readout[k]:.3f}")
            )
            for k in stock
        }
        summaries = {
            k: summary(data[k]) for k in ("first", "held", "common", "archived")
        }
        sequence = [readout, summary(fixed), *summaries.values()]
        deltas = [
            b["score_mean"] - a["score_mean"] for a, b in zip(sequence, sequence[1:])
        ]
        first64 = data["first"][:64]
        result = dict(
            archived_csv=sha(prior),
            stock=stock,
            stock_reproduced=all(
                stock[k] == item["metalpuffer_eval"][k] for k in stock
            ),
            traced_stock_match=compare_fields == stock,
            observed=summary(chain),
            first_12800=readout,
            fixed_200=summary(fixed),
            first_64=summary(first),
            matched_first_64=sum(a == b for a, b in zip(first, first64, strict=True)),
            by_initial_tick={
                str(t): summary([r for r in fixed if r["initial_tick"] == t])
                for t in range(3)
            },
            first_game=summaries,
            successive_deltas=deltas,
            held_minus_first=compare(data["held"], data["first"]),
            common_minus_held=compare(data["common"], data["held"]),
            archived_minus_common=compare(data["archived"], data["common"]),
            residual_gpu_minus_cpu=readout["score_mean"]
            - summaries["archived"]["score_mean"],
        )
        summary_report["trials"][name] = result
    return summary_report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("build", "run", "verify"))
    p.add_argument("--src", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.command == "build":
        require(a.src, "--src must be a new build directory")
        build(a.src.resolve())
    elif a.command == "run":
        require(a.src and a.out, "specify --src and new --out")
        run(a.src.resolve(), a.out.resolve())
    else:
        folder = a.out or OUT
        result = analyze(folder)
        require(
            result == read(folder / "summary.json"), "changed historical comparison"
        )
        for label, row in result["trials"].items():
            print(
                label,
                "stock",
                row["stock_reproduced"],
                "readout",
                row["traced_stock_match"],
                "matched initial games",
                row["matched_first_64"],
                "contrasts",
                row["successive_deltas"],
            )
