"""A session's seal: SHA256SUMS lists every file under the session directory with its SHA-256.

The runners write it when a phase or the archive ends. Evaluating checkpoints afterwards adds evals.json files, so
evaluation extends the seal (reseal). It does so only after checking every file the seal already lists, so a
changed or missing file stops the reseal and the old seal stays as evidence.

One file is written after its seal by design of the CUDA runner: the archive stage seals the session, and the runner
then records that stage in session.json. Such a session.json matches the seal when removing the archive stage's
record gives back exactly the sealed bytes; any other difference is a changed file.

File times (BENCHMARK_PLAN.md amendment 11): a copy can change a file's modification time and leave its bytes alone,
which no checksum shows. So the seal has a second file, MTIMES, with every file's st_mtime_ns, and SHA256SUMS lists
MTIMES like any other file. check_times compares the files with it after a copy. A reseal keeps every time MTIMES
already records and adds only the new files; a seal written before the amendment has no MTIMES and gets none.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner.envinfo import sha256_file  # noqa: E402

SUMS = "SHA256SUMS"
TIMES = "MTIMES"  # beside SHA256SUMS, in its order: "<st_mtime_ns>  <relative path>" for every file but these two
SESSION_RECORD = "session.json"
ARCHIVE_STAGE = "archive"
ARCHIVE_NOTE = (f"{SESSION_RECORD}: differs from the seal only by the {ARCHIVE_STAGE} stage's record, which the "
                "runner writes after sealing")
NO_TIMES_NOTE = f"{TIMES}: none, so file times cannot be checked (sealed before BENCHMARK_PLAN.md amendment 11)"
NS_PER_S = 1_000_000_000
# A tar archive written by Python stores times as floats, good to a fraction of a microsecond, so a file that
# travelled in one (the archive stage's records) still matches its recorded time within this.
TIME_TOLERANCE_NS = 1_000
TRUNCATED = "lost their sub-second part: a copy truncated them"  # check_times' two kinds of difference
DIFFERENT = f"differ from {TIMES}"
NAMED_TIMES = 3  # how many files each line of check_times names


def _files(root: Path, skip: tuple[str, ...]) -> list[Path]:
    """Every file under root in the seal's order, except those named in skip."""
    return [p for p in sorted(root.rglob("*")) if p.is_file() and p.name not in skip]


def _write_times(root: Path, recorded: dict[str, int]) -> None:
    """Writes MTIMES: a time already recorded is kept as it is, and any other file gets its time as it is now."""
    names = [str(p.relative_to(root)) for p in _files(root, (SUMS, TIMES))]
    lines = [f"{recorded[name] if name in recorded else (root / name).stat().st_mtime_ns}  {name}" for name in names]
    (root / TIMES).write_text("\n".join(lines) + "\n")


def _write_checksums(root: Path) -> None:
    lines = [f"{sha256_file(p)}  {p.relative_to(root)}" for p in _files(root, (SUMS,))]
    (root / SUMS).write_text("\n".join(lines) + "\n")


def write_sums(root: Path) -> None:
    """Seals root: MTIMES with every file's modification time, then SHA256SUMS over every file, MTIMES included."""
    _write_times(root, {})
    _write_checksums(root)


def read_sums(root: Path) -> dict[str, str] | None:
    """{relative path: SHA-256} from root's SHA256SUMS, or None if root has none."""
    path = root / SUMS
    if not path.exists():
        return None
    listed = {}
    for line in path.read_text().splitlines():
        if line.strip():
            digest, _, name = line.partition("  ")
            listed[name] = digest
    return listed


def read_times(root: Path) -> dict[str, int] | None:
    """{relative path: st_mtime_ns} from root's MTIMES, or None if root has none."""
    path = root / TIMES
    if not path.exists():
        return None
    listed = {}
    for line in path.read_text().splitlines():
        if line.strip():
            ns, _, name = line.partition("  ")
            if not ns.isdigit() or not name:
                raise ValueError(f"{TIMES}: a line that is not '<st_mtime_ns>  <relative path>': {line!r}")
            listed[name] = int(ns)
    return listed


def _sealed_before_archive(root: Path, digest: str) -> bool:
    """True when root's session.json, without the archive stage's record, is exactly the sealed file.

    The runner writes session.json as json.dumps(state, indent=1) (run_cuda._save_stage), so the bytes it sealed can
    be rebuilt from the current record."""
    try:
        state = json.loads((root / SESSION_RECORD).read_text())
    except (OSError, ValueError):
        return False
    stages = state.get("stages") if isinstance(state, dict) else None
    if not isinstance(stages, dict) or ARCHIVE_STAGE not in stages:
        return False
    before = {**state, "stages": {name: rec for name, rec in stages.items() if name != ARCHIVE_STAGE}}
    return hashlib.sha256(json.dumps(before, indent=1).encode()).hexdigest() == digest


def _matches(root: Path, name: str, digest: str) -> bool:
    if sha256_file(root / name) == digest:
        return True
    return name == SESSION_RECORD and _sealed_before_archive(root, digest)


def _listed_problems(root: Path, listed: dict[str, str]) -> list[str]:
    return [f"{name}: missing" if not (root / name).is_file() else f"{name}: changed"
            for name, digest in listed.items()
            if not (root / name).is_file() or not _matches(root, name, digest)]


def _archive_notes(root: Path) -> list[str]:
    digest = (read_sums(root) or {}).get(SESSION_RECORD)
    record = root / SESSION_RECORD
    if digest is None or not record.is_file() or sha256_file(record) == digest:
        return []
    return [ARCHIVE_NOTE] if _sealed_before_archive(root, digest) else []


def seal_notes(root: Path) -> list[str]:
    """What a reader of a passing check should still know: the archive stage's late record, and a seal that records
    no file times, so that check_times had nothing to compare."""
    unrecorded = (root / SUMS).exists() and not (root / TIMES).exists()
    return [*_archive_notes(root), *([NO_TIMES_NOTE] if unrecorded else [])]


def check_sums(root: Path) -> list[str]:
    """Every listed file that is missing or changed, then every file that is not listed."""
    listed = read_sums(root)
    if listed is None:
        return [f"{SUMS}: missing (the archive stage writes it)"]
    present = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and p.name != SUMS)
    return _listed_problems(root, listed) + [f"{name}: not in {SUMS}" for name in present if name not in listed]


def _time_change(recorded_ns: int, now_ns: int) -> str | None:
    """How a file's time differs from the recorded one: not at all (None) within the tolerance; TRUNCATED when it is
    now exactly the recorded time's whole second, and that time had a sub-second part; DIFFERENT otherwise."""
    if abs(now_ns - recorded_ns) <= TIME_TOLERANCE_NS:
        return None
    sub_second = recorded_ns % NS_PER_S
    return TRUNCATED if sub_second and now_ns == recorded_ns - sub_second else DIFFERENT


def check_times(root: Path) -> list[str]:
    """The files whose modification time no longer matches MTIMES, as one line for each kind of difference, not for
    each file: a copy that changes one time changes thousands. Empty for a seal without MTIMES. The session record
    is skipped, because the archive stage rewrites it after sealing, and so is a missing file, which check_sums
    reports."""
    try:
        recorded = read_times(root) or {}
    except ValueError as err:  # MTIMES itself is damaged: said here, and check_sums reports it as changed
        return [str(err)]
    checked = {name: ns for name, ns in recorded.items() if name != SESSION_RECORD and (root / name).is_file()}
    changes = {name: _time_change(ns, (root / name).stat().st_mtime_ns) for name, ns in checked.items()}
    return [f"{len(names)} of {len(checked)} file times {kind} (first: {', '.join(names[:NAMED_TIMES])})"
            for kind in (TRUNCATED, DIFFERENT) if (names := [n for n, change in changes.items() if change == kind])]


def reseal(root: Path) -> None:
    """Extends root's seal to the files added since it was written; leaves an unsealed root alone. A seal with MTIMES
    keeps every time it records, because a copy may have changed the files' own since, and gains the new files'
    times. A seal without MTIMES gains none: times read now, perhaps from a copy, would be invented."""
    listed = read_sums(root)
    if listed is None:
        return
    problems = _listed_problems(root, listed)
    if problems:
        raise SystemExit(f"{root}: not resealed, because files the seal lists no longer match it: "
                         + "; ".join(problems))
    recorded = read_times(root)
    if recorded is not None:
        _write_times(root, recorded)
    _write_checksums(root)
