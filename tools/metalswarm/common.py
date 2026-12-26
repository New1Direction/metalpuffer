"""Small, local-only primitives. No campaign state is taken from environment flags."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT = Path.home() / "MetalSwarm-lab" / "campaign"
CONTRACT = json.loads((HERE / "contract.json").read_text())
PIN = CONTRACT["baseline"]
SCHEDULE = CONTRACT["schedule"]
EXACT = "4ab252af0f919161a65938949ba0d90431fb90c9"
DAY = SCHEDULE["duration_s"]


class Invalid(ValueError):
    """An experimental requirement failed."""


class Blocked(RuntimeError):
    """A prerequisite is unavailable. No scientific claim may be inferred."""


def require(condition, reason):
    if not condition:
        raise Invalid(reason)


def finite(value, name):
    require(type(value) in (float, int) and math.isfinite(value), f"nonfinite or missing {name}")
    return value


def canonical(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))


def strict_loads(data):
    def invalid(s):
        raise Invalid(f"nonfinite {s}")

    def unique(items):
        obj = dict(items)
        require(len(obj) == len(items), "duplicate JSON key")
        return obj

    return json.loads(data, parse_constant=invalid, object_pairs_hook=unique)


def read(file):
    return strict_loads(Path(file).read_bytes())


def digest(data):
    return hashlib.sha256(data if isinstance(data, bytes) else canonical(data).encode()).hexdigest()


def sha(file):
    with Path(file).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic(file, data, *, replace=True, mode=0o600):
    """Rename within the same volume. An exclusive write cannot overwrite evidence."""
    file = Path(file)
    if not isinstance(data, bytes):
        data = (json.dumps(data, allow_nan=False, indent=2, sort_keys=True) + "\n").encode()
    file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=file.parent, prefix=".pending-")
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
            out.flush()
            os.fchmod(fd, mode)
            os.fsync(fd)
        if replace:
            os.replace(tmp, file)
        else:
            os.link(tmp, file)
        dfd = os.open(file.parent, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        Path(tmp).unlink(missing_ok=True)


def seal(file, obj):
    atomic(file, obj, replace=False, mode=0o400)


@contextlib.contextmanager
def lock(file, *, wait=False):
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(file, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "r+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError as exc:
            raise Blocked(f"busy lock {file.name}") from exc
        yield handle


MACHINE = Path("/tmp/metalpuffer-metalswarm.lock")
# Readers may inspect audits, inference and builds, but never compute a report during a launch.
MEASURING = Path("/tmp/metalpuffer-metalswarm-timed.lock")
BUILDER = Path("/tmp/build.lock")


def clean_env():
    keep = {"PATH", "HOME", "USER", "LOGNAME", "LANG", "TMPDIR", "DEVELOPER_DIR", "SDKROOT"}
    env = {k: v for k, v in os.environ.items() if k in keep}
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        GIT_TERMINAL_PROMPT="0",
        GIT_OPTIONAL_LOCKS="0",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        LC_ALL="C",
    )
    return env


def git(cwd, *args, binary=False, input=None):
    # No fetch, remote, push, submodule or host hooks in swarm worktrees.
    require(
        args[0]
        in {
            "rev-parse",
            "diff",
            "status",
            "show",
            "ls-files",
            "ls-tree",
            "worktree",
            "add",
            "commit",
            "apply",
            "cat-file",
            "log",
            "format-patch",
            "write-tree",
            "commit-tree",
            "update-ref",
        },
        "git action outside scope",
    )
    out = subprocess.run(
        [
            "git",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "commit.gpgSign=false",
            "-c",
            "protocol.allow=never",
            "-C",
            cwd,
            *args,
        ],
        input=input,
        check=True,
        stdout=subprocess.PIPE,
        env=clean_env(),
        timeout=90,
    )
    return out.stdout if binary else out.stdout.decode().strip()


def run(args, cwd, log, *, timeout=600, deadline=None, env=None, pass_fds=(), heartbeat=None):
    """Run a fixed argv in its own group, preserving output and timeout evidence."""
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    if deadline is not None:
        timeout = min(timeout, deadline - time.time())
    if timeout <= 0:
        raise Blocked("deadline reached")
    start = time.monotonic()
    with log.open("xb") as out:
        proc = subprocess.Popen(
            list(map(str, args)),
            cwd=cwd,
            env=env or clean_env(),
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            pass_fds=pass_fds,
        )
        try:
            while True:
                left = timeout - (time.monotonic() - start)
                if left <= 0:
                    raise subprocess.TimeoutExpired(args, timeout)
                try:
                    code = proc.wait(timeout=min(5, left) if heartbeat else left)
                    break
                except subprocess.TimeoutExpired:
                    if heartbeat:
                        heartbeat()
                    else:
                        raise
        except BaseException:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise
    if code:
        raise Invalid(f"{Path(args[0]).name} exited {code}, see {log}")
    return time.monotonic() - start


def inventory(folder, *, exclude=()):
    return {
        str(f.relative_to(folder)): sha(f)
        for f in sorted(Path(folder).rglob("*"))
        if f.is_file() and not f.is_symlink() and not set(f.parts).intersection(exclude)
    }


def free_gb(folder):
    return shutil.disk_usage(folder).free / (1024**3)
