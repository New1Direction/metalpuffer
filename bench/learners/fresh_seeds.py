#!/usr/bin/env python3
"""Check that no file in any local branch mentions a number inside a seed block.

    python3 bench/learners/fresh_seeds.py 3300000001 30000

Reads every version of every file at the tip of every branch and tag, and
unpacks .gz records. Give --skip for the files that declare the block.
"""
import argparse
import gzip
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def tips():
    """One path for each distinct file at the tip of any ref."""
    files = {}
    for ref in git("for-each-ref", "--format=%(refname)").split():
        for line in git("ls-tree", "-r", ref).splitlines():
            head, path = line.split("\t")
            _, kind, blob = head.split()
            if kind == "blob":
                files.setdefault(blob, path)
    return files


def contents(files):
    with subprocess.Popen(["git", "cat-file", "--batch"], cwd=ROOT, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as reader:
        for blob, path in files.items():
            reader.stdin.write(blob.encode()+b"\n")
            reader.stdin.flush()
            size = int(reader.stdout.readline().split()[2])
            data = reader.stdout.read(size)
            reader.stdout.read(1)
            yield path, gzip.decompress(data) if path.endswith(".gz") else data


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("first", type=int)
    p.add_argument("count", type=int)
    p.add_argument("--skip", nargs="*", default=["bench/learners/TEN_THOUSAND.md", "bench/learners/ten_thousand.py",
                                                 "bench/learners/fresh_seeds.py"])
    options = p.parse_args()
    if options.first < 0 or options.count <= 0 or options.first+options.count > 2**32:
        p.error("the block must be a non-empty range of unsigned 32-bit seeds")
    block = range(options.first, options.first+options.count)
    # A four-billion seed can be written as 4000000000, 4_000_000_000 or 4,000,000,000.
    # Keep the common leading digits literal so scanning large records is inexpensive.
    low, high = str(block[0]), str(block[-1])
    patterns = set()
    for width in range(len(low), len(high)+1):
        digits = [a if a == b and low[:i] == high[:i] else r"\d"
                  for i, (a, b) in enumerate(zip(low, high))] if len(low) == len(high) else [r"\d"]*width
        for sep in ("", "_", ","):
            parts = [("" if not i or (width-i) % 3 else sep)+d for i, d in enumerate(digits)]
            patterns.add("".join(parts))
    number = re.compile(("(?:"+"|".join(sorted(patterns, reverse=True))+r")(?!\d)").encode())
    files = tips()
    read, found, examples = 0, 0, []
    for path, data in contents(files):
        read += len(data)
        if path in options.skip:
            continue
        for match in number.finditer(data):
            if match.start() and data[match.start()-1:match.start()].isdigit():
                continue
            value = int(match.group().replace(b",", b""))
            if value in block:
                found += 1
                if len(examples) < 20:
                    examples.append((path, value))
    print(f"{len(files):,} files, {read/1e9:.1f} GB unpacked, {found} numbers inside "
          f"{block[0]:,} to {block[-1]:,}")
    for path, value in examples:
        print(f"  {value}  {path}")
    sys.exit(bool(found))


if __name__ == "__main__":
    main()
