"""A session's seal: SHA256SUMS lists every file under the session directory with its SHA-256.

The runners write it when a phase or the archive ends. Evaluating checkpoints afterwards adds evals.json files, so
evaluation extends the seal (reseal). It does so only after checking every file the seal already lists, so a
changed or missing file stops the reseal and the old seal stays as evidence.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner.envinfo import sha256_file  # noqa: E402

SUMS = "SHA256SUMS"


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


def _listed_problems(root: Path, listed: dict[str, str]) -> list[str]:
    return [f"{name}: missing" if not (root / name).is_file() else f"{name}: changed"
            for name, digest in listed.items()
            if not (root / name).is_file() or sha256_file(root / name) != digest]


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
