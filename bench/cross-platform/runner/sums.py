"""A session's seal: SHA256SUMS lists every file under the session directory with its SHA-256.

The runners write it when a phase or the archive ends. Evaluating checkpoints afterwards adds evals.json files, so
evaluation extends the seal (reseal). It does so only after checking every file the seal already lists, so a
changed or missing file stops the reseal and the old seal stays as evidence.

One file is written after its seal by design of the CUDA runner: the archive stage seals the session, and the runner
then records that stage in session.json. Such a session.json matches the seal when removing the archive stage's
record gives back exactly the sealed bytes; any other difference is a changed file.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner.envinfo import sha256_file  # noqa: E402

SUMS = "SHA256SUMS"
SESSION_RECORD = "session.json"
ARCHIVE_STAGE = "archive"
ARCHIVE_NOTE = (f"{SESSION_RECORD}: differs from the seal only by the {ARCHIVE_STAGE} stage's record, which the "
                "runner writes after sealing")


def write_sums(root: Path) -> None:
    lines = [f"{sha256_file(p)}  {p.relative_to(root)}" for p in sorted(root.rglob("*")) if p.is_file() and p.name != SUMS]
    (root / SUMS).write_text("\n".join(lines) + "\n")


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


def seal_notes(root: Path) -> list[str]:
    """What a reader of a passing check should still know: today, only the archive stage's late record."""
    digest = (read_sums(root) or {}).get(SESSION_RECORD)
    record = root / SESSION_RECORD
    if digest is None or not record.is_file() or sha256_file(record) == digest:
        return []
    return [ARCHIVE_NOTE] if _sealed_before_archive(root, digest) else []


def check_sums(root: Path) -> list[str]:
    """Every listed file that is missing or changed, then every file that is not listed."""
    listed = read_sums(root)
    if listed is None:
        return [f"{SUMS}: missing (the archive stage writes it)"]
    present = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and p.name != SUMS)
    return _listed_problems(root, listed) + [f"{name}: not in {SUMS}" for name in present if name not in listed]


def reseal(root: Path) -> None:
    """Extends root's seal to the files added since it was written; leaves an unsealed root alone."""
    listed = read_sums(root)
    if listed is None:
        return
    problems = _listed_problems(root, listed)
    if problems:
        raise SystemExit(f"{root}: not resealed, because files the seal lists no longer match it: "
                         + "; ".join(problems))
    write_sums(root)
