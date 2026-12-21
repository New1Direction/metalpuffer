"""Generate, replay and verify the separately specified CPU portability probe."""

import argparse
from decimal import Decimal, localcontext
import gzip
import io
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

from common import HERE, BUILD, RAW, CONFIG, ROOT, read, require, dump
from cuda_control import load_math
from evidence import archive_names, digest
from evaluate import parse, summarize as check_games

SCORES = RAW / "host_tests/scores"


def summarize(rows, n):
    """Make the auxiliary SD stable on CPython before and after 3.11."""
    result = check_games(rows, n)
    scores = [row[2] for row in rows]
    # These are small integers. Avoid rounding the variance to binary64
    # before taking its square root. No change to the scoring function.
    numerator = n * sum(x * x for x in scores) - sum(scores) ** 2
    with localcontext() as ctx:
        ctx.prec = 80
        variance = Decimal(numerator) / (n * (n - 1))
        result["score_sd"] = float(variance.sqrt())
    return result


def probes():
    fixtures = RAW / "fixtures"
    meta = read(fixtures / "check/validation.json")
    for label, f, layers in [
        ("mpw", "old_metal_s601.mpw.gz", 2),
        ("puffer", "old_cuda_s101.bin", 4),
    ]:
        weights = (fixtures / f).read_bytes()
        if f.endswith("gz"):
            weights = gzip.decompress(weights)
        episodes = (fixtures / "check" / (label + ".csv.gz")).read_bytes()
        rec = meta[label]
        require(
            digest(weights) == rec["checkpoint_sha256"]
            and digest(episodes) == rec["episode_sha256"],
            "reader control",
        )
        yield "old_" + label, label, layers, 210101, weights, episodes
    for key in "ABH":
        base = RAW / "metal/confirm" / ("confirm-" + key + "-241031")
        checkpoint = read(base / "run.json")["checkpoints"][-1]
        with zipfile.ZipFile(base / "evidence.zip") as z:
            weights, episodes = [z.read(n) for n in archive_names(checkpoint)]
        require(
            digest(weights) == checkpoint["sha256"]
            and digest(episodes) == checkpoint["episode_sha256"],
            "confirmation checkpoint",
        )
        yield (
            key,
            checkpoint["format"],
            checkpoint["layers"],
            7241031,
            weights,
            episodes,
        )


def batch():
    return gzip.decompress((CONFIG / "inference.gz").read_bytes())


def stage(dest):
    require((dest / "cases.txt").is_file(), "stage the oracle sources first")
    require(not (dest / "policies.txt").exists(), "use a new staging folder")
    (dest / "sample.dat").write_bytes(batch())
    (dest / "rounding.bin").write_bytes(load_math())
    for k in ("score_compare.cpp", "score_host.sh"):
        shutil.copy2(HERE / "tests" / k, dest)
    shutil.copy2(HERE / "native/trace_cpu.c", dest)
    rows = []
    for label, kind, layers, seed, weights, _ in probes():
        policy = dest / (label + ".weights")
        policy.write_bytes(weights)
        subprocess.run(
            [
                BUILD / "trace_cpu",
                dest / "sample.dat",
                dest / (label + ".mac"),
                str(layers),
                kind,
                policy,
            ],
            cwd=ROOT,
            check=True,
        )
        rows.append(f"{label} {kind} {layers} {seed}")
    (dest / "policies.txt").write_text("\n".join(rows) + "\n")


def compare(file, mac):
    text = file.read_text().split("BEGIN-SCORES\n")[1]
    head, sep, _ = text.partition("END-SCORES\n")
    require(sep, "missing end of scoring probe")
    lines = iter(head.splitlines())
    result = {}
    for name, kind, layers, seed, weights, episodes in probes():
        require(
            next(lines) == f"POLICY {name} {kind} {layers} {seed}",
            "wrong CPU scoring policy",
        )

        def checksum(filename):
            h, fn = next(lines).split()
            require(fn == filename and len(h) == 64, "wrong input file")
            return h

        require(checksum(name + ".weights") == digest(weights), "wrong export")
        expected = checksum(name + ".mac")
        require(checksum("sample.dat") == digest(batch()), "wrong fixed batch")
        independence = json.loads(next(lines))
        current = checksum(name + ".test")
        trace = json.loads(next(lines))
        require(
            independence["mismatches"] == 0
            and independence["compared"] == 2688
            and trace["decisions"] == 4096
            and trace["hidden"]["n"] == 4096 * 32 * layers
            and trace["logits"]["n"] == 4096 * 3,
            "trace coverage",
        )
        ref = parse(io.StringIO(gzip.decompress(episodes).decode()))[:32]
        summary = {
            "weights": digest(weights),
            "seed": seed,
            "protocol": "32 lanes, one episode per lane",
            "trace_mac": expected,
            "trace_test": current,
            "trace": trace,
            "batch_test": independence,
            "original": summarize(ref, 32),
        }
        if mac:
            require(current == expected, "ARM trace self-comparison")
        for mode in ["local"] if mac else ["local", "control"]:
            require(next(lines) == "RUN " + mode, "wrong mode")
            call = json.loads(next(lines))
            require(
                call["seed"] == seed
                and call["max_steps"] == 36000
                and call["envs"] == 32
                and call["episodes_per_env"] == 1
                and call["policy"] == kind + ":" + name + ".weights",
                "wrong evaluation protocol",
            )
            rows = sorted(parse(io.StringIO("\n".join(next(lines) for _ in range(33)))))
            metrics = summarize(rows, 32)
            require(
                round(32 * call["score_mean"]) == 32 * metrics["score"]
                and call["agent_steps"] == metrics["decisions"],
                "unexpected score",
            )
            changed = [a[0] for a, b in zip(ref, rows, strict=True) if a != b]
            summary[mode] = {
                "different_lanes": changed,
                "summary": metrics,
                "different_scores": sum(
                    a[2] != b[2] for a, b in zip(ref, rows, strict=True)
                ),
            }
            if mac:
                require(not changed, "arm64 archived game mismatch")
        result[name] = summary
    require(next(lines, None) is None, "extra scores")
    return result


def report(folder):
    result = {"diagnostic_only": True, "cuda_executed": False, "batch": digest(batch())}
    for key in ("arm64", "linux"):
        result[key] = compare(folder / (key + ".txt"), key == "arm64")
    for name, row in result["arm64"].items():
        require(
            row["trace_mac"] == result["linux"][name]["trace_mac"],
            "changed CPU control",
        )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["stage", "summarize", "verify"])
    ap.add_argument("folder", type=Path, nargs="?", default=SCORES)
    args = ap.parse_args()
    dest = args.folder.resolve()
    if args.action == "stage":
        stage(dest)
    elif args.action == "summarize":
        dump(dest / "summary.json", report(dest))
    else:
        require(
            read(dest / "summary.json") == report(dest), "different host comparison"
        )
        print("PASS archived CPU control integrity")
