"""PufferLib at the pinned commit: fetching it, checking it against the vendored files, building it, and checking the
configuration each run resolved.

The pin is the header of reference/MANIFEST.sha256 (repository, branch, commit). Every file listed there must match,
byte for byte, in the checkout, so the CUDA machine builds exactly the source the reference was made from.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
XP = HERE.parent
MANIFEST = XP / "reference" / "MANIFEST.sha256"
TRAIN_BINARY = "puffer"  # what ./build.sh ENV --cu writes in the checkout
METRICS_SECTION = "metrics"  # PufferLib's run log: the resolved ini, then [metrics]
FLAGS_WITHOUT_VALUE = ("--headless",)  # not training parameters; check_pufferlib_overrides skips them too


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path: Path = MANIFEST) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """The header's key: value pairs, and (sha256, file) for every listed file."""
    meta: dict[str, str] = {}
    files: list[tuple[str, str]] = []
    for line in path.read_text().splitlines():
        if line.startswith("#"):
            key, _, value = line[1:].strip().partition(":")
            if value:
                meta[key.strip()] = value.strip()
        elif line.strip():
            digest, name = line.split(maxsplit=1)
            files.append((digest, name.strip()))
    return meta, files


def pin(path: Path = MANIFEST) -> dict[str, str]:
    meta, _ = read_manifest(path)
    missing = [k for k in ("repository", "branch", "commit") if k not in meta]
    if missing:
        raise ValueError(f"{path.name} header lacks {missing}")
    return {"repository": meta["repository"], "branch": meta["branch"], "commit": meta["commit"]}


def verify_checkout(checkout: Path, path: Path = MANIFEST) -> list[str]:
    """Files listed in the manifest that are missing from the checkout or differ from it; empty when all match."""
    _, files = read_manifest(path)
    return [name for digest, name in files
            if not (checkout / name).is_file() or _sha256(checkout / name) != digest]


def _git(checkout: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(checkout), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def fetch(checkout: Path, log: Path, manifest: Path = MANIFEST) -> dict:
    """Clones the pinned repository (or reuses a clone), checks out the pinned commit and checks it."""
    want = pin(manifest)
    with log.open("a") as out:
        if not (checkout / ".git").exists():
            subprocess.run(["git", "clone", "--branch", want["branch"], want["repository"], str(checkout)],
                           check=True, stdout=out, stderr=subprocess.STDOUT)
        subprocess.run(["git", "-C", str(checkout), "fetch", "origin", want["commit"]], check=True, stdout=out,
                       stderr=subprocess.STDOUT)
        subprocess.run(["git", "-C", str(checkout), "checkout", "--detach", want["commit"]], check=True, stdout=out,
                       stderr=subprocess.STDOUT)
    head = _git(checkout, "rev-parse", "HEAD")
    if head != want["commit"]:
        raise SystemExit(f"checkout is at {head}, not the pinned {want['commit']}")
    if _git(checkout, "status", "--porcelain", "--untracked-files=no"):
        raise SystemExit(f"{checkout} has local changes to tracked files: PufferLib must be built unmodified")
    differing = verify_checkout(checkout, manifest)
    if differing:
        raise SystemExit(f"files differ from reference/MANIFEST.sha256: {differing}")
    branch_head = _git(checkout, "rev-parse", f"origin/{want['branch']}")
    return {**want, "head": head, "branch_head_now": branch_head, "files_verified": len(read_manifest(manifest)[1])}


def build(checkout: Path, log: Path, env: dict[str, str]) -> dict:
    """PufferLib's own build, unmodified: ./build.sh breakout --cu, with NVCC_ARCH and library paths from env."""
    with log.open("a") as out:
        done = subprocess.run(["bash", "build.sh", "breakout", "--cu"], cwd=checkout, env={**os.environ, **env},
                              stdout=out, stderr=subprocess.STDOUT)
    binary = checkout / TRAIN_BINARY
    if done.returncode != 0 or not binary.exists():
        raise SystemExit(f"./build.sh breakout --cu failed (exit {done.returncode}); see {log}")
    return {"command": ["bash", "build.sh", "breakout", "--cu"], "env": env, "binary": TRAIN_BINARY,
            "sha256": _sha256(binary)}


def parse_run_log(text: str) -> dict[str, dict[str, str]]:
    """The resolved configuration at the top of a PufferLib run log, as {section: {key: value text}}."""
    sections: dict[str, dict[str, str]] = {}
    current: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1].strip()
            if current == METRICS_SECTION:
                break
            sections.setdefault(current, {})
        elif "=" in line and current is not None:
            key, _, value = line.partition("=")
            sections[current][key.strip()] = value.strip()
    return sections


def _same_value(asked: str, logged: str) -> bool:
    try:
        return float(asked) == float(logged)  # PufferLib prints numbers with %.17g, which round-trips exactly
    except ValueError:
        return asked == logged


def resolved_mismatches(cmd: list[str], run_log_text: str) -> list[str]:
    """Every --section.key=value override in cmd that the run log does not show with the same value."""
    resolved = parse_run_log(run_log_text)
    problems = []
    for arg in cmd:
        if not arg.startswith("--") or arg in FLAGS_WITHOUT_VALUE:
            continue
        key, _, asked = arg[2:].partition("=")
        section, _, name = key.replace("-", "_").rpartition(".")
        logged = resolved.get(section, {}).get(name)
        if logged is None:
            problems.append(f"{section}.{name}: not in the run log")
        elif not _same_value(asked, logged):
            problems.append(f"{section}.{name}: asked {asked}, ran {logged}")
    return problems
