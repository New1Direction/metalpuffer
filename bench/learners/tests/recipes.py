"""Compare original argument vectors and the ordered digest of the follow-up commands."""
from pathlib import Path
import hashlib
import json
import shlex
import sys

B = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(B))
from campaign import TASKS, read
from recipe import cohort, render
from validate import insist


def check(task):
    filename = B/"raw/confirm"/f"{task}.jsonl.gz"
    commands = (row for row in read(filename)
                if row["event"] == "run" and row.get("role") != "fixed")
    count = 0
    for r, (arm, args) in zip(commands, cohort(task), strict=True):
        insist(arm == r["arm"] and shlex.split(render(args)) == r["cmd"],
               task, r["label"], "command mismatch")
        count += 1
    return count


if __name__ == "__main__":
    primary = sum(check(name) for name in TASKS)
    digest = hashlib.sha256()
    extra = 0
    for task in ("keycorridor", "memory", "multiroom", "obstructedmaze"):
        for block in range(10):
            for arm, options in cohort(task,block):
                args = [arm, shlex.split(render(options))]
                digest.update(json.dumps(args,separators=(",",":")).encode()+b"\n")
                extra += 1
    insist(digest.hexdigest()=="45abdf8a3f22a8c29dc4a4e6c55504df9192b7e206c7b1437d438c2803efa231",
           "follow-up command digest")
    insist(primary == 8240 and extra == 2168, "study size", primary, extra)
    print(f"PASS {primary:,} primary and {extra:,} candidate or control commands")
