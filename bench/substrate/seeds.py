#!/usr/bin/env python3
"""Claim a block of training seeds once, for every worktree and session on this Mac.

    python3 bench/substrate/seeds.py claim FIRST 10000 "why"
    python3 bench/substrate/seeds.py list

A claim is refused if it overlaps an earlier claim, or if any file on any local branch mentions a seed inside it. The
second check reads about 7 GB and takes two minutes.
"""
import argparse
import json
import re
import subprocess
import sys

from ledger import COPY, ROOT, shared

LIMIT = 2**32
RESERVED = json.loads(COPY.with_name("reserved.json").read_text())


def archived(first, count):
    """Previously used or set aside, including blocks whose private records stay local."""
    return any(first < r["first"]+r["count"] and r["first"] < first+count for r in RESERVED)


class Taken(Exception):
    """Someone has already used one of these seeds."""


def mentions(first, count):
    """Places in the repository that name a seed in the block."""
    done = subprocess.run([sys.executable, "bench/learners/fresh_seeds.py", str(first), str(count), "--skip",
                           str(COPY.relative_to(ROOT))], cwd=ROOT, capture_output=True, text=True)
    if done.returncode not in (0, 1) or not re.search(r"\d+ numbers inside", done.stdout):
        raise RuntimeError(f"the seed check failed: {done.stderr[-2000:]}")
    if done.returncode and len(done.stdout.splitlines()) < 2:
        raise RuntimeError("the seed check returned no examples")
    return done.stdout.splitlines()[1:] if done.returncode else []


def claims(entries):
    return [e["data"] for e in entries if e["kind"] == "seeds"]


def claim(ledger, first, count, purpose, scan=mentions):
    if first < 0 or count < 1 or first+count > LIMIT:
        raise ValueError("seeds must be a non-empty block of unsigned 32-bit numbers")

    if archived(first, count):
        raise Taken("overlaps an archived seed block")

    def free(entries):
        for old in claims(entries):
            if first < old["first"]+old["count"] and old["first"] < first+count:
                raise Taken(f"{old['first']}..{old['first']+old['count']-1} is taken: {old['purpose']}")
    free(ledger.entries())
    found = scan(first, count)
    if found:
        raise Taken(f"the repository already mentions {len(found)} or more of these seeds, first: {found[0].strip()}")
    return ledger.append("seeds", dict(first=first, count=count, purpose=purpose), check=free)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = p.add_subparsers(dest="action", required=True)
    new = actions.add_parser("claim")
    new.add_argument("first", type=int)
    new.add_argument("count", type=int)
    new.add_argument("purpose")
    actions.add_parser("list")
    options = p.parse_args()
    ledger = shared()
    if options.action == "claim":
        try:
            claim(ledger, options.first, options.count, options.purpose)
        except (Taken, ValueError) as problem:
            sys.exit(f"REFUSED: {problem}")
    for c in claims(ledger.entries()):
        print(f"{c['first']:>13,} to {c['first']+c['count']-1:>13,}  {c['purpose']}")


if __name__ == "__main__":
    main()
