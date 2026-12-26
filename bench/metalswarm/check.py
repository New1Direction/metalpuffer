#!/usr/bin/env python3
"""Check both MetalSwarm studies offline, without starting a campaign."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# The archived verification runner and its exact trainer live together here.
VERIFIER = "e23aba0475e284b55c7e6a28d782a3a525357268"


def git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def check_sources() -> None:
    """Prove the archived tests exercise the very same verifier shipped here."""
    if subprocess.call(["git", "cat-file", "-e", VERIFIER + "^{commit}"], cwd=ROOT,
                       stderr=subprocess.DEVNULL):
        raise ValueError(f"Missing verifier {VERIFIER}. Fetch the full verification history first.")
    manifest = HERE / "manifest.json"
    require(not git("diff", "--name-only", VERIFIER, "--", "tools/metalswarm",
                    "bench/metalswarm/manifest.json"), "The verification code or manifest has changed")
    require(not git("ls-files", "--others", "--exclude-standard", "--", "tools/metalswarm"),
            "Unexpected files in tools/metalswarm")
    data = json.loads(manifest.read_text())
    require(git("rev-parse", VERIFIER + ":tools/metalswarm") == data["engine_tree"],
            "Verifier code differs from the recorded version")
    require(git("rev-parse", data["reference"] + "^{tree}") == data["tree"],
            "The release tree differs from the manifest")
    for name, expected in data["tracked_tables"].items():
        path = HERE / name
        require(path.parent == HERE and not path.is_symlink()
                and hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"Changed table {name}")


def check_verifier(folder: Path, tests: bool) -> None:
    check_sources()
    # Only the disposable local clone borrows objects. Never switch or prune
    # a user's worktree, run the watchdog or write to a live campaign.
    clone = folder / "verifier"
    git("clone", "--quiet", "--shared", "--no-checkout", "--", str(ROOT), str(clone))
    git("checkout", "--quiet", "--detach", VERIFIER, cwd=clone)
    unused = folder / "unused"
    command = [sys.executable, "-B", "-m", "tools.metalswarm", "start",
               "--agents", "32", "--hours", "24", "--root", str(unused), "--validate-only"]
    result = json.loads(subprocess.check_output(command, cwd=clone, text=True))
    manifest = json.loads((HERE / "manifest.json").read_text())
    require(result["revision"] == VERIFIER and result["reference"] == manifest["reference"]
            and result["contract"] == manifest["contract"], "Wrong engine or contract")
    require(result["launched"] is False and not unused.exists(), "Validation started a campaign")
    print(json.dumps(result, indent=2), flush=True)
    if tests:
        subprocess.run([sys.executable, "-B", "-m", "unittest", "discover",
                        "-s", "tools/metalswarm/tests", "-v"], cwd=clone, check=True)


def journal_bytes() -> bytes:
    """Preserve Lab.check's history check when replaying outside the repository."""
    file = HERE / "lab/state/journal.jsonl"
    journal = file.read_bytes()
    require(journal.endswith(b"\n"), "Incomplete lab journal")
    committed = subprocess.check_output(["git", "show", f"HEAD:{file.relative_to(ROOT)}"], cwd=ROOT)
    require(journal.startswith(committed), "Lab journal lost or changed committed events")
    return journal


def check_lab(folder: Path) -> None:
    # Lab() can repair the journal and rebuild its database. Give it a copy
    # of the committed inputs, never the checkout's working database.
    state = folder / "state"
    state.mkdir()
    journal = journal_bytes()
    (state / "journal.jsonl").write_bytes(journal)
    shutil.copytree(HERE / "lab/state/store", state / "store")
    lab = [sys.executable, "-B", str(HERE / "lab/lab.py")]
    subprocess.run([sys.executable, "-B", "-c", "import evaluator; evaluator.require_lock()"],
                   cwd=HERE / "lab", check=True)
    subprocess.run([*lab, "--state", str(state), "verify"], cwd=ROOT, check=True)
    require((state / "journal.jsonl").read_bytes() == journal, "Lab verification changed the journal")
    bundles = git("ls-files", "--", "bench/metalswarm/lab/bundles/*.tar.gz").splitlines()
    require(bundles, "Missing lab bundles")
    for bundle in bundles:
        subprocess.run([*lab, "check-bundle", bundle], cwd=ROOT, check=True)


def check_campaign() -> None:
    import ledger

    submissions = [h for f in sorted(ledger.INBOX.glob("*.json")) for h in ledger.load(f)]
    require(submissions and sorted(submissions, key=lambda h: h["slug"]) == ledger.load(ledger.MERGED),
            "Ledger differs from the submitted hypotheses")
    problems = ledger.check_all(submissions)
    require(not problems, "\n".join(problems))
    experiments = json.loads((HERE / "experiments.json").read_text())
    patches = {spec["patch"] for key, spec in experiments.items() if key != "_" and "patch" in spec}
    require(patches, "No experiment patches registered")
    for patch in sorted(patches):
        file = (HERE / patch).resolve()
        require(file.parent == HERE / "patches", f"Unexpected patch location {patch}")
        git("apply", "--check", "--whitespace=error-all", str(file))
    print(f"OK {len(submissions)} hypotheses and {len(patches)} patches", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--test-verifier", action="store_true", help="also run the pinned verification suite")
    group.add_argument("--validate-only", action="store_true", help="check only the verification launcher")
    args = parser.parse_args()
    # A Git hook may export an index or worktree. Do not carry either into the clone.
    for name in ("GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE", "GIT_COMMON_DIR"):
        os.environ.pop(name, None)
    os.environ.update(GIT_NO_REPLACE_OBJECTS="1", GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0")
    try:
        with tempfile.TemporaryDirectory(prefix="metalswarm-check-") as tmp:
            folder = Path(tmp).resolve()
            if not args.validate_only:
                check_campaign()
                check_lab(folder)
            check_verifier(folder, args.test_verifier)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"MetalSwarm check failed. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
