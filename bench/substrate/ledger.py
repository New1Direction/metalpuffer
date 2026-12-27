#!/usr/bin/env python3
"""One append-only record of seeds, plans and runs, shared by every worktree of this repository.

    python3 bench/substrate/ledger.py check

Each entry holds the hash of the one before it, so an edited entry breaks the chain.
Check historical copies where available. Keep the working ledger private.
Without an external copy this cannot catch a truncation or a full rewrite.
"""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COPY = HERE/"ledger.jsonl"
GENESIS = "0"*64


class Broken(Exception):
    """The ledger is not what was written."""


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def seal(entry):
    return dict(entry, hash=hashlib.sha256(encode(entry).encode()).hexdigest())


def parse(text, name="ledger"):
    """Read and verify a whole chain."""
    if text and not text.endswith("\n"):
        raise Broken(f"{name}: the last entry is half-written")
    found, previous = [], GENESIS
    for i, line in enumerate(text.splitlines()):
        try:
            entry = json.loads(line)
            body = {k: v for k, v in entry.items() if k != "hash"}
            good = entry["seq"] == i and entry["previous"] == previous and seal(body)["hash"] == entry["hash"]
        except (ValueError, KeyError, TypeError, AttributeError):
            good = False
        if not good:
            raise Broken(f"{name}: entry {i} was changed, moved or removed")
        found.append(entry)
        previous = entry["hash"]
    return found


class Ledger:
    def __init__(self, folder, start=None):
        """A ledger that does not exist yet continues from `start`, the committed copy, if there is one."""
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.file = self.folder/"ledger.jsonl"
        self.start = start

    def text(self):
        return self.file.read_text() if self.file.exists() else ""

    def entries(self):
        return parse(self.text())

    @contextmanager
    def locked(self):
        with (self.folder/"ledger.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not self.file.exists() and self.start and self.start.exists():
                parse(self.start.read_text(), str(self.start))
                self.file.write_bytes(self.start.read_bytes())
            yield

    def _write(self, entries, kind, data):
        entry = seal(dict(seq=len(entries), time=datetime.now(timezone.utc).isoformat(timespec="seconds"), kind=kind,
                          data=data, previous=entries[-1]["hash"] if entries else GENESIS))
        with self.file.open("a") as f:
            f.write(encode(entry)+"\n")
            f.flush()
            os.fsync(f.fileno())
        return entry

    def _load(self):
        """All entries. A line cut off by a crash was never acknowledged, so it becomes an entry of its own."""
        whole, newline, torn = self.text().rpartition("\n")
        found = parse(whole+newline)
        if torn:
            os.truncate(self.file, len((whole+newline).encode()))
            found.append(self._write(found, "torn", dict(text=torn)))
        return found

    def append(self, kind, data, check=None):
        """Add one entry. `check` sees all entries under the lock and may raise to refuse it."""
        with self.locked():
            found = self._load()
            if check:
                check(found)
            return self._write(found, kind, data)

    def publish(self, copy):
        """Export into an explicit local file. Never copy home paths."""
        with self.locked():
            found = self._load()
            if copy.exists():
                agree(found, parse(copy.read_text(), str(copy)), str(copy))
            text = self.text()
            if any(prefix in text for prefix in (str(Path.home())+"/", "/Users/", "/home/")):
                raise Broken("this ledger contains private paths")
            copy.write_text(text)
        return len(found)

    def check(self, copy=COPY):
        """Compare the live ledger with every committed copy. Returns how many commits agree."""
        found = self.entries()
        where = dict(cwd=copy.parent, capture_output=True, text=True, check=True)
        commits = subprocess.run(["git", "log", "--all", "--format=%H", "--", copy.name], **where).stdout.split()
        for commit in commits:
            old = subprocess.run(["git", "show", f"{commit}:./{copy.name}"], **where).stdout
            agree(found, parse(old, f"commit {commit[:8]}"), f"commit {commit[:8]}")
        return len(commits)


def shared():
    """The one real ledger. It lives inside .git, which all worktrees of the repository share."""
    common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout.strip()
    return Ledger(Path(common)/"metalsubstrate", start=COPY)


def agree(found, old, name):
    if len(old) > len(found) or (old and found[len(old)-1]["hash"] != old[-1]["hash"]):
        raise Broken(f"the ledger does not continue from {name}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("check",))
    p.parse_args()
    ledger = shared()
    try:
        commits = ledger.check()
        print(f"LEDGER OK: {len(ledger.entries())} entries, {commits} committed copies agree")
    except Broken as problem:
        sys.exit(f"LEDGER BROKEN: {problem}")


if __name__ == "__main__":
    main()
