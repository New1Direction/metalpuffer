"""Compare extracted engine inputs to the source hashes in every task archive."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "raw"


def check(root, study):
    digest = hashlib.sha256()
    for name in ("Makefile", "src/main.mm", "src/protein_selection.hpp", "src/protein.mm"):
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    for folder in ("src/learners", "shaders/learners", "envs/minigrid"):
        for file in sorted((root / folder).iterdir()):
            if file.suffix in {".h", ".hpp", ".metal", ".mm"}:
                digest.update(file.relative_to(root).as_posix().encode())
                digest.update(file.read_bytes())
    files = sorted((RAW / study).glob("*.jsonl.gz"))
    if len(files) != 16:
        raise ValueError(f"Expected 16 archives for {study}")
    for file in files:
        with gzip.open(file) as stream:
            if json.loads(next(stream))["sources"] != digest.hexdigest():
                raise ValueError(f"Source mismatch for {file}")
    print(study, digest.hexdigest(), "matched all 16 tasks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("repeat", type=Path)
    args = parser.parse_args()
    check(args.original, "confirm")
    check(args.repeat, "replication")
