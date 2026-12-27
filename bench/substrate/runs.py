"""Run one command under the memory limits and record it, whether it works or not.

Every run writes a `launch` entry before it starts and an `ended` entry after. A launch with no end was cut off, for
example by a power cut. `recover` closes it as a failure. A failed run never gets a score and is never replaced. A new
try is a new launch, and both stay in the ledger.
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"bench/learners"))
import memwatch


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def private(text):
    """Keep local paths out of the run record."""
    return str(text).replace(str(ROOT), ".").replace(str(Path.home()), "~")


def launch(ledger, study, arm, command, folder, timeout=3600):
    """Returns the launch number, whether it worked, why not, and where its output is."""
    program = ROOT/command[0]
    seq = ledger.append("launch", dict(study=study, arm=arm, command=list(map(private, command)),
                                       program=sha256(program) if program.is_file() else None))["seq"]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    output = folder/f"{seq:05d}-{arm}.jsonl"
    done = memwatch.watch(command, output, timeout=timeout)
    reason = done["stopped"] or ((done["error"] or f"exit code {done['rc']}")[-2000:] if done["rc"] else None)
    reason = reason and private(reason)
    ledger.append("ended", dict(launch=seq, ok=reason is None, reason=reason, sha256=sha256(output),
                                bytes=output.stat().st_size, memory=done["memory"]))
    return dict(launch=seq, ok=reason is None, reason=reason, output=str(output), launch_ns=done["launch_ns"],
                exit_ns=done["exit_ns"], memory=done["memory"])


def recover(ledger):
    """Close launches that never ended. Call this only while holding the machine lock."""
    entries = ledger.entries()
    ended = {e["data"]["launch"] for e in entries if e["kind"] == "ended"}
    cut = [e["seq"] for e in entries if e["kind"] == "launch" and e["seq"] not in ended]
    for seq in cut:
        ledger.append("ended", dict(launch=seq, ok=False, reason="interrupted"))
    return cut
