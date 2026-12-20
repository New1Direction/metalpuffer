"""Keep partial policies, raw logs and failing checkpoints, without rerunning a failed seed."""

import argparse
from pathlib import Path
import zipfile
from common import HERE, read, require, sha, dump
from train import clean


def retain(folder, backend, phase):
    base = folder / phase
    plan = read(base / "plan.json")
    for j in plan["jobs"]:
        target = base / j["id"]
        if not (target / "run.json").exists():
            continue
        r = read(target / "run.json")
        if r["complete"] or (target / "failure.json").exists():
            continue
        matches = []
        for scratch in (HERE / "work").glob(f"{backend}-{phase}-*/{j['id']}"):
            f = scratch / "output.log"
            if f.exists() and (target / "process.log").is_file():
                if (
                    clean(f.read_text(errors="replace"), scratch)
                    != (target / "process.log").read_text()
                ):
                    continue
            if all(
                (scratch / f"{c['steps']}.csv.gz").is_file()
                and sha(scratch / f"{c['steps']}.csv.gz") == c["episode_sha256"]
                for c in r["checkpoints"]
            ):
                matches.append(scratch)
        require(len(matches) == 1, f"ambiguous scratch directory {j['id']}")
        work = matches[0]
        archive = target / "partial.zip"
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
            for f in sorted(work.rglob("*")):
                if f.is_file():
                    data = f.read_bytes()
                    if f.suffix in (".log", ".jsonl", ".ini"):
                        data = clean(data.decode(errors="replace"), work).encode()
                    z.writestr(f.relative_to(work).as_posix(), data)
        dump(
            target / "failure.json",
            dict(
                error=r.get("error"),
                archive=sha(archive),
                input_sha256=sha(target / "run.json"),
                checkpoints=len(r["checkpoints"]),
            ),
        )
        print(j["id"], "archived", len(r["checkpoints"]), "checkpoints", sha(archive))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=["metal", "cuda"])
    p.add_argument("phase")
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    retain(a.folder.resolve(), a.backend, a.phase)
