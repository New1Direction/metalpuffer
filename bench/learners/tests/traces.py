"""Compare a fresh differential run to the archived trace digests."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from campaign import read

BASE = Path(__file__).resolve().parents[1]/"raw"


def index(file):
    rows = {}
    for record in read(file):
        record.pop("seconds")
        k = record["task"]
        if (k in rows or not record["passed"] or not record["metal"]
                or record["transitions"]!=1_000_000):
            raise ValueError(record)
        rows[k] = record
    if sorted(rows)!=list(range(16)):
        raise ValueError("Missing task")
    return rows


def main(folder):
    expected = index(BASE/"parity.jsonl")
    if index(folder/"parity.jsonl")!=expected:
        raise ValueError("Differential trace changed")
    if list(read(BASE/"edges.jsonl"))!=list(read(folder/"edges.jsonl")):
        raise ValueError("Directed or pixel check changed")
    print("PASS 16,000,000 Farama decisions, all trace digests and directed cases")


if __name__=="__main__":
    main(Path(sys.argv[1]))
