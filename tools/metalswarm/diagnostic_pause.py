"""Cooperative scheduling boundaries for CPU diagnostics. No changes to campaign slots."""

from __future__ import annotations

import time
from pathlib import Path

from .common import Blocked, lock, read, require, seal, sha


class Suspended(Blocked):
    """The next measurement has never started."""


HOLD = "operator requested a diagnostic pause"
EXPIRED = "diagnostic expired before the host was idle"
RESUMABLE = {"Blocked: " + EXPIRED, "Suspended: " + EXPIRED, "Suspended: " + HOLD}


def owner(folder):
    root = Path(folder).expanduser().resolve()
    for name in ("schedule.json", "plan.json", "replays/plan.json"):
        file = root / name
        if file.is_file():
            plan = read(file)
            require(
                (plan.get("eligible") is False or plan.get("type") == "untimed CPU verification")
                and not plan.get("profile")
                and not file.stat().st_mode & 0o222,
                "not a sealed diagnostic schedule",
            )
            return root, name, sha(file)
    raise Blocked("wait for the diagnostic plan to be sealed")


def request(folder, *, clear=False):
    root, name, value = owner(folder)
    f = root / ".pause-diagnostic.json"
    with lock(root / ".pause-control.lock"):
        if clear:
            require(f.is_file(), "no diagnostic pause requested")
        if not f.exists():
            seal(f, dict(schedule=name, identity=value, at=time.time_ns()))
        entry = read(f)
        require(
            entry["schedule"] == name and entry["identity"] == value and type(entry["at"]) is int,
            "pause belongs to another schedule",
        )
        receipt = root / "pauses" / (str(entry["at"]) + ".json")
        if clear:
            seal(receipt.with_suffix(".released.json"), dict(pause=entry, at=time.time_ns()))
            f.unlink()
        return dict(state="cleared" if clear else "requested", acknowledged=receipt.is_file(), plan=value)


def boundary(folder):
    root = Path(folder)
    f = root / ".pause-diagnostic.json"
    if not f.exists():
        return
    with lock(root / ".pause-control.lock", wait=True):
        if not f.is_file():
            return
        entry = read(f)
        _, name, value = owner(root)
        require(
            entry["identity"] == value and entry["schedule"] == name and type(entry["at"]) is int,
            "diagnostic pause schedule drift",
        )
        receipt = root / "pauses" / (str(entry["at"]) + ".json")
        if not receipt.exists():
            seal(receipt, dict(pause=entry, acknowledged=time.time_ns()))
        raise Suspended(HOLD)


def pause_aware_wait(folder, seconds):
    until = time.monotonic() + seconds
    while True:
        boundary(folder)
        remaining = until - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(0.5, remaining))
