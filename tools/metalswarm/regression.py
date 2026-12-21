"""Reuse the repository's FlashPPO release control, including its 48 pairs per game.

Bind the two revisions for this experiment without changing any commands,
acceptance checks, game seeds or observer files.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .common import PIN, Blocked, require, seal
from .monitor import quiet


def compare(reference, revision, out, deadline):
    sys.path.insert(0, str(reference / "bench/flash_regression"))
    import audit
    import run

    run.PINS.update(before=PIN, after=revision)
    require(audit.PINS == run.PINS, "release checker pins")
    orig = run.pair

    def paired(*args):
        while True:
            if time.time() > deadline - 15:
                raise Blocked("insufficient time for next regression pair")
            try:
                quiet(out)
                break
            except Blocked:
                time.sleep(3)
        return orig(*args)

    run.pair = paired
    out.mkdir(parents=True, exist_ok=False)
    run.make(out, "shipping")
    run.launch(out, "shipping", True)
    run.launch(out, "shipping", False)
    evidence = out / "evidence"
    refs = {"shipping": audit.sources(evidence, "shipping")}
    audit.block(evidence, "shipping", True, refs)
    rows = audit.block(evidence, "shipping", False, refs)
    reports = audit.describe(rows)
    seal(out / "summary.json", reports)
    require(all(r["pass_return"] and r["pass_sps"] for r in reports.values()), "shared trainer regression")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ref", type=Path)
    p.add_argument("revision")
    p.add_argument("out", type=Path)
    p.add_argument("deadline", type=float)
    args = p.parse_args()
    compare(args.ref, args.revision, args.out, args.deadline)
