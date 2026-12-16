#!/usr/bin/env python3
"""Measure other processes' GPU time around a benchmark run (no sudo needed).

The IORegistry keeps a running total of GPU time per Metal client (AGXDeviceUserClient AppUsage
accumulatedGPUTime, in ns). Two snapshots around a run give each other process's share of the run's
wall time. Clients are matched by registry id; one opened during the interval counts in full, and one
closed during it is missed (its time is gone from the second snapshot). metalpuffer's clients never count.

  gpu_foreign.py snap FILE          write a snapshot (with its wall-clock time) to FILE
  gpu_foreign.py diff BEFORE AFTER  print "<share%> <top process list>" for the interval
"""
import json
import re
import subprocess
import sys
import time
from itertools import groupby

CLIENT_RE = re.compile(r"\+-o AGXDeviceUserClient\b.*?\bid (0x[0-9a-fA-F]+)")
CLIENT_START_RE = re.compile(r"^(?=[ |]*\+-o AGXDeviceUserClient\b)", re.M)
CREATOR_RE = re.compile(r'"IOUserClientCreator" = "pid (\d+), ([^"]*)"')
GPU_TIME_RE = re.compile(r'"accumulatedGPUTime"=(\d+)')


def client_record(block: str) -> tuple[str, tuple[str, int]] | None:
    """(registry id, ("pid:name", GPU ns)) for one client's block of `ioreg -l` output, or None for other text.
    ioreg prints a client's AppUsage before its IOUserClientCreator, so both are read from the client's own block."""
    header = CLIENT_RE.search(block)
    if not header:
        return None
    creator = CREATOR_RE.search(block)
    who = f"{creator.group(1)}:{creator.group(2)}" if creator else "?:?"
    ns = sum(int(t) for line in block.splitlines() if '"AppUsage"' in line for t in GPU_TIME_RE.findall(line))
    return header.group(1), (who, ns)


def snapshot() -> dict[str, tuple[str, int]]:
    """Every Metal client: registry id -> ("pid:name", GPU ns so far)."""
    out = subprocess.run(["ioreg", "-r", "-c", "AGXDeviceUserClient", "-l", "-w0"],
                         capture_output=True, text=True, check=False).stdout
    return dict(r for r in map(client_record, CLIENT_START_RE.split(out)) if r is not None)


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "snap":
        with open(sys.argv[2], "w") as fh:
            json.dump({"t": time.time(), "clients": snapshot()}, fh)
        return 0
    if len(sys.argv) == 4 and sys.argv[1] == "diff":
        with open(sys.argv[2]) as fh:
            a = json.load(fh)
        with open(sys.argv[3]) as fh:
            b = json.load(fh)
        wall = max(1e-3, b["t"] - a["t"])
        before = a["clients"]
        # GPU ns each client used in the interval, by process; a client opened during the interval starts from 0.
        used = sorted((who, ns - before.get(cid, (who, 0))[1]) for cid, (who, ns) in b["clients"].items()
                      if not who.endswith(":metalpuffer"))
        per_process = ((sum(d for _, d in grp), who) for who, grp in groupby(used, key=lambda u: u[0]))
        deltas = sorted(((d / 1e9 / wall * 100.0, who.split(":", 1)[1]) for d, who in per_process if d > 0),
                        reverse=True)
        share = sum(p for p, _ in deltas)
        top = ",".join(f"{name}={p:.1f}" for p, name in deltas[:3] if p >= 0.1)
        print(f"{share:.1f} {top or '-'}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
