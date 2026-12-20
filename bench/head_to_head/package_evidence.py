"""Seal a new folder, including failure records, and check the portable bundle."""

import argparse
import hashlib
from pathlib import Path
import tarfile

from common import dump, read, require, sha


def contents(folder):
    files = sorted(folder.rglob("*"))
    require(not any(f.is_symlink() for f in files), "refusing external link")
    return {
        str(f.relative_to(folder)): sha(f)
        for f in files
        if f.is_file() and f != folder / "inventory.json"
    }


def pack(folder):
    entries = contents(folder)
    manifest = folder / "inventory.json"
    archive = folder.with_name(folder.name + ".tar.gz")
    require(not manifest.exists() and not archive.exists(), "previous evidence present")
    dump(manifest, entries)
    with tarfile.open(archive, "x:gz", compresslevel=4) as out:
        for file in [*entries, "inventory.json"]:
            meta = out.gettarinfo(str(folder / file), arcname=folder.name + "/" + file)
            meta.uid = meta.gid = 0
            meta.uname = meta.gname = ""
            with (folder / file).open("rb") as stream:
                out.addfile(meta, stream)
    expected = dict(entries)
    expected["inventory.json"] = sha(manifest)
    with tarfile.open(archive, "r:gz") as f:
        for item in f:
            name = Path(item.name).relative_to(folder.name).as_posix()
            require(item.isfile() and name in expected, "unexpected tar member")
            require(
                hashlib.sha256(f.extractfile(item).read()).hexdigest()
                == expected.pop(name),
                "bad bundle",
            )
    require(not expected, "incomplete bundle")
    digest = sha(archive)
    archive.with_suffix(".gz.sha256").write_text(digest + "  " + archive.name + "\n")
    print("Bundle", archive, "SHA-256", digest)


def verify(folder):
    require(
        read(folder / "inventory.json") == contents(folder),
        "incomplete or changed evidence folder",
    )
    print("PASS portable inventory", folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("verify", "pack"))
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    (verify if args.operation == "verify" else pack)(args.folder.resolve())
