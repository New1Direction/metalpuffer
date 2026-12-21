"""Cross-check historical evaluation and host portability controls separately."""

from __future__ import annotations

import csv
import gzip
import json
import re
import struct
from pathlib import Path

from canonical import CANONICAL
from common import MANIFESTS, RAW, read, require, sha
from cuda_control import load_math
from evidence import digest
from historical import HISTORY, validate
from replay_history import PRIOR


def history():
    folder = HISTORY / "rescored"
    stats = validate(folder)
    require(stats == read(folder / "summary.json"), "historical scores")
    for label, block in stats.items():
        require(
            block["episodes"] == 30720
            and block["score_sums_identical"] == block["counts_identical"] == 30
            and block["lane_checks"]
            == block["lane_checks_identical"]
            == (30 if label.startswith("metal") else 0),
            "different historical control " + label,
        )
    old = read(HISTORY / "cuda_parity.json")
    require(
        old["historical_only"] and len(old["records"]) == 31, "missing old diagnostics"
    )
    for row in old["records"].values():
        require("RTX 5090" in row["data"]["device"], "unexpected historical device")
    games = 0
    for item in read(PRIOR / "report.json")["checks"]:
        key = item["run"] + "-" + Path(item["checkpoint"]).name
        data = RAW / "metal/historical"
        audit = read(data / (key + ".json"))
        checkpoint = RAW / "fixtures" / (key + ".gz")
        previous = PRIOR / (key + ".episodes.csv")
        result = data / (key + ".episodes.csv.gz")
        require(
            audit["historical_control_only"]
            and audit["checkpoint"]
            == digest(gzip.decompress(checkpoint.read_bytes()))
            == item["sha256"]
            and sha(previous) == audit["historical_csv"]
            and sha(result) == audit["paired_csv"]
            and not audit["new_pairs_different"]
            and not audit["old_reference_changed"],
            "incorrect historical inputs",
        )
        for kind, expected in audit["gate"].items():
            require(
                sha(RAW / "metal" / (kind + ".json")) == expected,
                "different historical gate",
            )
        report = audit["report"]
        require(
            report["seed"] == 900003
            and not report["trig_substituted"]
            and report["result"]["max_steps"] == 36000
            and report["result"]["paired"]["never_diverged"] == 4096,
            "historical protocol",
        )
        with previous.open() as old_csv, gzip.open(result, "rt") as new_csv:
            rows = list(csv.DictReader(new_csv))
            require(len(rows) == 4096, "incomplete paired evaluation")
            for i, (a, b) in enumerate(zip(csv.DictReader(old_csv), rows, strict=True)):
                require(
                    int(a["env"]) == int(b["env"]) == i and b["diverged_at"] == "-1",
                    "different lane or trajectory",
                )
                for keyname in ("score", "truncated", "steps"):
                    field = "reference_" + keyname
                    require(
                        a[field] == b[field] == b["native_" + keyname],
                        "paired games differ",
                    )
                games += 1
            points = sum(int(row["reference_score"]) for row in rows)
            for k in ("reference", "native"):
                require(
                    round(report["result"][k]["score_mean"] * 4096) == points,
                    "historical game score",
                )
    require(games == 8192, "historical trial coverage")
    return dict(
        final_policies=sum(x["score_sums_identical"] for x in stats.values()),
        episodes=sum(x["episodes"] for x in stats.values()),
        paired_games=games,
        prior_cuda_reports=len(old["records"]),
    )


def host_controls():
    folder = RAW / "host_tests"
    reference = read(CANONICAL)["runs"]
    mac = read(folder / "arm64.json")
    linux = read(folder / "linux_x86_64.json")
    require(set(mac) == set(linux) == set(reference), "host coverage")
    for name, row in mac.items():
        require(
            all(
                row[k] == reference[name][k]
                for k in ("transitions", "episodes", "ref_discrete", "ref_float")
            ),
            "arm64 signature",
        )
        require(linux[name]["transitions"] == row["transitions"], "x86 coverage")
    discrete = [
        key
        for key in sorted(mac)
        if mac[key]["ref_discrete"] != linux[key]["ref_discrete"]
    ]
    fp = [
        key for key in sorted(mac) if mac[key]["ref_float"] != linux[key]["ref_float"]
    ]
    require(
        discrete == ["free", "lockstep", "long"] and fp == discrete + ["walls"],
        "host differences",
    )
    data = read(folder / "long_drift.json")
    require(
        data["tape"] == read(MANIFESTS / "tapes.json")["long"]
        and not data["input_historical"],
        "drift tape",
    )
    require(data["mac_control"]["state"]["changed"] == 0, "macOS self-comparison")
    comparisons = {(r["mode"], r["trig"]): r for r in data["linux"]}
    require(len(comparisons) == len(data["linux"]) == 4, "drift controls")
    for mode in ("lockstep", "free"):
        row = comparisons[mode, "mac"]
        require(
            row["lanes"] * row["steps"] == mac["long"]["transitions"]
            and row["state_mismatch_steps"] == row["discrete_mismatch_steps"] == 0
            and row["misses"] == row["observations"]["changed"] == 0
            and row["episodes"] == row["apple_episodes"] == mac["long"]["episodes"],
            "substitution diagnostic",
        )
    natural = comparisons["free", "local"]
    require(
        natural["episodes"] == linux["long"]["episodes"]
        and natural["apple_episodes"] == mac["long"]["episodes"]
        and natural["discrete_mismatch_steps"] == 230248
        and natural["first_state"]["step"] == 145
        and natural["first_discrete"]["step"] == 4901,
        "host disagreement record",
    )
    require(
        comparisons["lockstep", "local"]["state_mismatch_steps"] == 169
        and not comparisons["lockstep", "local"]["discrete_mismatch_steps"],
        "lockstep record",
    )
    domain = folder / "domain"
    binary = load_math()
    require(len(binary) == 1372241 * 12, "rounding domain count")
    last = 0
    for key, _, _ in struct.iter_unpack("<Iff", binary):
        require(0x39000000 <= key < 0x40800000 and last < key, "unordered math table")
        last = key
    expected = (domain / "exhaustive-arm.txt").read_text().splitlines()[1].split()[0]
    log = (domain / "math.txt").read_text().splitlines()
    require(
        any(s.startswith(expected + " ") for s in log)
        and any(s.startswith(digest(binary) + " ") for s in log),
        "inconsistent math stream",
    )
    observed = [json.loads(s) for s in log if s.startswith("{")]
    require(
        len(observed) == len(mac)
        and {r["case"]: r for r in observed}
        == read(domain / "linux_control.json")
        == mac,
        "Linux math diagnostic",
    )
    compiler = folder / "compiler"
    require(
        not read(compiler / "environment.json")["cuda_executed"],
        "offline checks mislabeled",
    )
    build = (compiler / "linked.txt").read_text().splitlines()
    score = next(json.loads(s) for s in build if s.startswith("{"))
    uniform = read(RAW / "fixtures/check/validation.json")["uniform"]
    require(
        score["score_mean"] == uniform["score"]
        and score["episodes"] == uniform["episodes"]
        and score["seed"] == uniform["seed"],
        "uniform CPU fixture",
    )
    links = (compiler / "trainer-links.txt").read_text().splitlines()
    expected_links = {
        f"PASS link {kind} {mode}"
        for kind in ("puffer", "stock", "trace", "update", "profile")
        for mode in ("matched", "native")
        if (kind, mode) != ("update", "native")
    }
    require(
        {line for line in links if line.startswith("PASS link ")} == expected_links
        and "PASS all CUDA trainer links" in links
        and "CONTROL RESULT 0" in links,
        "incomplete offline link checks",
    )
    require(
        "PASS linked diagnostic CUDA replay" in build
        and "PASS linked primary CUDA replay" in build
        and "CONTROL RESULT 0" in build,
        "incomplete replay build",
    )
    initial = (compiler / "kit-restore.txt").read_text()
    require(
        all(
            line in initial
            for line in (
                "PASS evidence integrity",
                "PASS independent M4 estimates, 120 runs and 45 survival curves",
                "LINKED-AUDIT",
                "LINKED-EVALUATOR",
                "libacl.so.1",
                "CONTROL RESULT 1",
            )
        ),
        "missing kit outcome",
    )
    repaired = (compiler / "kit-extract.txt").read_text()
    require(
        "CONTROL RESULT 0" in repaired
        and read(MANIFESTS / "portable.json")["raylib"]["sha256"] in repaired,
        "dependency extraction",
    )
    full = (compiler / "kit-build.txt").read_text()
    binaries = re.findall(r"^CHECK (\w+) (\w+) ([0-9a-f]{64})$", full, re.M)
    require(
        len(binaries) == 9
        and {
            f"PASS link {kind} {name.removesuffix('_impl').split('_')[1]}"
            for kind, name, _ in binaries
        }
        == expected_links
        and "PASS 9 instrument and stock builds without launch" in full
        and "uniform 1024 identical" in full
        and full.count("all 32 trajectories identical to original evaluator") == 2
        and "PASS-clean" in full
        and "CONTROL RESULT 0" in full,
        "packaged offline build evidence",
    )
    return dict(
        packaged_links=len(binaries),
        offline_trainer_links=len(expected_links),
        cases=len(mac),
        x86_different_discrete=discrete,
        x86_different_float=fp,
        math_control_matches=len(observed),
        cuda_executed=False,
    )


def post_study():
    """All checks are on the archived post-study controls, never training."""
    import host_population
    import host_scores
    import legacy_eval
    import repeatability
    import static_chunks

    scores = host_scores.SCORES
    prefix = host_scores.report(scores)
    require(prefix == read(scores / "summary.json"), "host scoring probe")
    expanded = host_population.population(scores)
    require(expanded == read(scores / "population.json"), "host scoring population")
    modes = expanded["policies"].values()
    for arm in modes:
        require(
            all(arm[k]["same_first_32_as_unsplit"] for k in ("local", "control"))
            and arm["mac"]["episodes"] == 1024
            and arm["control"]["rows_different"] == 0,
            "host population or trig control",
        )
    original = repeatability.restored()
    require(
        original == read(RAW / "replication/comparison.json")
        and original["artifacts"] == original["identical_artifacts"] == 31
        and original["same_update"]
        and all(r["all_cases_equal"] for r in original["parity"].values()),
        "clean build evidence",
    )
    plans = read(RAW / "metal/smoke/plan.json")
    control = read(repeatability.OUT / "plan.json")
    require(
        control["artifacts"] == plans["artifacts"] and control["gate"] == plans["gate"],
        "changed split experiment inputs",
    )
    same = static_chunks.cross()
    require(
        same["identical"] == same["negative_controls"] == 24,
        "different disabled controls",
    )
    repeats = {}
    for name, folder in (
        ("original", repeatability.OUT),
        ("cyclic", static_chunks.ARCHIVE),
    ):
        data = read(folder / "summary.json")
        require(
            not data["incomplete"] and len(data["pairs"]) == 36, "split check coverage"
        )
        repeats[name] = data["by_share"]
        for key, row in data["pairs"].items():
            fraction = key.split("-")[-1]
            for actual in row["reported_shares"]:
                if fraction == "0":
                    require(actual == {}, "unexpected CPU work")
                else:
                    require(set(actual) == {"lag", "sync"}, "missing share report")
                    if fraction == "0.25":
                        require(
                            all(x == "0.250" for x in actual.values()),
                            "fixed fraction differed",
                        )

    previous = legacy_eval.analyze(legacy_eval.OUT)
    require(
        previous == read(legacy_eval.OUT / "summary.json"),
        "historical protocol controls",
    )
    provenance = read(legacy_eval.OUT / "plan.json")["inputs"]
    require(
        provenance["same_stock_binary"]
        and provenance["stock"]["metalpuffer"]
        == read(legacy_eval.ORIGINAL)["binaries"]["metalpuffer_sha256"],
        "different historical build",
    )
    for v in previous["trials"].values():
        require(
            v["stock_reproduced"]
            and v["traced_stock_match"]
            and v["matched_first_64"] == 64,
            "unexpected historical observation",
        )
    return dict(
        diagnostic_only=True,
        host_prefix_decisions=sum(
            v["trace"]["decisions"] for v in prefix["linux"].values()
        ),
        final_games=sum(v["mac"]["episodes"] for v in modes),
        different_rows=sum(v["local"]["rows_different"] for v in modes),
        changed_scores=sum(v["local"]["scores_different"] for v in modes),
        unchanged_after_trig=sum(
            v["mac"]["episodes"] - v["control"]["rows_different"] for v in modes
        ),
        identical_artifacts=original["identical_artifacts"],
        repeated_smoke=original["smoke"]["complete"],
        disabled_checks=same,
        within_condition=repeats,
        historical_gpu_rebuilt=provenance["same_stock_binary"],
        legacy_policies=len(previous["trials"]),
    )
