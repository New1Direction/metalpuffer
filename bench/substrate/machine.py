"""One lock for the whole Mac, plus a look at how busy it is.

Three separate locks already exist here: one for each MetalSwarm generation and one for builds. None of them blocks the
others. This takes all three, or none, so a timed run cannot overlap a campaign or a build that uses any of them. The
kernel releases them if the process dies.
"""
import fcntl
import re
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"bench/learners"))
import memwatch

LOCKS = (Path("/tmp/metalpuffer-metalswarm.lock"), Path(tempfile.gettempdir())/"metalswarm.lock",
         Path("/tmp/build.lock"))
QUIET_IDLE, QUIET_SWAP = 90, 100_000_000


class Busy(Exception):
    """Something else is using the Mac."""


def running_trainers():
    """Trainers started without any lock."""
    return [int(pid) for pid in subprocess.run(["pgrep", "-x", "metalpuffer"], capture_output=True,
                                               text=True).stdout.split()]


@contextmanager
def exclusive(files=LOCKS, trainers=running_trainers):
    with ExitStack() as held:
        for file in files:
            handle = held.enter_context(file.open("a"))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise Busy(f"another job holds {file}") from None
        found = trainers()
        if found:
            raise Busy(f"a trainer is already running, process {found[0]}")
        yield


def command(*args):
    return subprocess.run(args, capture_output=True, text=True).stdout


def gpu_busy():
    """Percent. The first reading can be left over from earlier work, so only the last of three counts."""
    for _ in range(3):
        found = re.search(r'"Device Utilization %"=(\d+)', command("ioreg", "-r", "-d", "1", "-c", "IOAccelerator"))
        time.sleep(0.5)
    return int(found.group(1)) if found else None


def state():
    """What the Mac is doing now. `quiet` follows the rule for publishable times."""
    idle = re.findall(r"([\d.]+)% idle", command("top", "-l", "2", "-s", "1", "-n", "0"))
    limits = re.findall(r"= (\d+)", command("pmset", "-g", "therm"))
    now = memwatch.mac()
    row = dict(cpu_idle=float(idle[-1]) if idle else 0.0, gpu_busy=gpu_busy(),
               swap=now["swap"], pressure=memwatch.LEVELS[now["pressure"]], thermal_limits=list(map(int, limits)))
    row["quiet"] = (row["cpu_idle"] >= QUIET_IDLE and row["swap"] <= QUIET_SWAP and row["pressure"] == "normal"
                    and not row["thermal_limits"])
    return row
