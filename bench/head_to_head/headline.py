"""Recompute the single-host results table printed in the report."""

from __future__ import annotations

import argparse
from common import HERE, MANIFESTS, read, require

START = "<!-- BEGIN outcomes -->"
END = "<!-- END outcomes -->"


def table(report):
    require(
        "cuda" not in report and not report["paired"],
        "only the archived M4 series belongs here",
    )
    section = report["metal"]
    confirm = section["confirm"]
    b = confirm["B"]
    m = b["metrics"]
    t = section["thermal"]["B"]["metrics"]
    price = read(MANIFESTS / "measurement_notes.json")["prices"][0]["price"]

    def target(k, key="train_s"):
        return b["thresholds"][str(k)][key]["km"]["median"]

    def sps(row):
        return f"{row['metrics']['steady_sps']['median'] / 1e6:.3f}M"

    require(section["supplemental"]["canonical"], "missing compatible environment")
    rows = [
        (
            "Environment parity",
            "Stock failed. Corrected FP16, JIT and FP32 passed locally",
            "Unverified",
        ),
        ("Matched training SPS · A", sps(confirm["A"]), "—"),
        ("Best native training SPS · B", sps(b), "—"),
        ("Sustained native SPS · B", sps(section["thermal"]["B"]), "—"),
    ]
    for k in (100, 300, 500, 700, 800):
        rows.append((f"Time to {k}", f"{target(k):.3f} s", "—"))
    rows.extend(
        [
            ("Launch through verified 700", f"{target(700, 'verified_s'):.3f} s", "—"),
            ("Steps to 700", f"{target(700, 'steps'):,.0f}", "—"),
            (
                "Final independent CPU score",
                f"{m['final_score']['mean']:.2f} / 864",
                "—",
            ),
            (
                "Successful seeds at 700",
                f"{b['thresholds']['700']['train_s']['success']['k']}/{b['n']} reached it, {b['final_at_700']['k']}/{b['n']} finished above it",
                "—",
            ),
            ("Fresh process startup", f"{1000 * m['startup_s']['median']:.1f} ms", "—"),
            ("Fresh launch through exit", f"{m['cold_s']['median']:.3f} s", "—"),
            (
                "Peak memory · max physical footprint",
                f"{m['footprint_bytes']['maximum'] / 2**20:.2f} MiB",
                "—",
            ),
            (
                "Energy through verified 700",
                f"{m['to_700_J']['median']:.1f} J · PSTR estimate",
                "—",
            ),
            (
                "Performance per US dollar",
                f"{t['steady_sps']['median'] / price:,.0f} sustained steps/s",
                "—",
            ),
        ]
    )
    return "\n".join(
        [
            START,
            "| Metric | MetalPuffer M4 | PufferLib RTX 5090 | Ratio |",
            "|---|---|---|---|",
            *(f"| {label} | {val} | {gpu} | — |" for label, val, gpu in rows),
            END,
        ]
    )


def check():
    expected = table(read(HERE / "derived/summary.json"))
    text = (HERE / "RESULTS.md").read_text()
    require(
        text.count(START) == text.count(END) == 1 and expected in text,
        "headline table differs from estimates",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    if p.parse_args().check:
        check()
        print("PASS headline table")
    else:
        print(table(read(HERE / "derived/summary.json")))
