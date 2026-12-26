"""Reconstitute development variants and validate their sources against every trial."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile

import compare
from campaign import ROOT, read
from validate import insist

HERE = Path(__file__).resolve().parent
PATCHES = HERE/"variants"
ARCHIVES = Path(os.environ.get("MP_VARIANT_RECORDS", HERE.parent/"raw/variants"))
PUBLIC = "6c161f16f4ac09d928283d735e5f7ea74c256a4f"


def design():
    v = json.loads((PATCHES/"design.json").read_text())
    insist(set(v)=={f.stem for f in PATCHES.glob("*.diff")} and "ref" not in v,"patch list")
    rev, = {d["revision"] for d in v.values()}
    for name,d in v.items():
        insist(name.isidentifier(),"invalid variant name")
        patch = (PATCHES/(name+".diff")).read_bytes()
        insist(hashlib.sha256(patch).hexdigest()==d["sha256"],"patch hash",name)
    return v,rev


def recover(dest,names,build):
    v,rev = design()
    insist(rev=="10f143439ac29347d51b747ce9219b6785dd40eb","unknown recorded base")
    archive = subprocess.check_output(["git","archive",PUBLIC,"Makefile","src","envs","shaders"],cwd=ROOT)
    for name in names:
        patches = []
        piece = name
        while piece!="ref":
            insist(piece in v and piece not in patches,"variant chain",name,piece)
            patches.append(piece)
            piece = v[piece]["parent"]
        tree = dest/name
        tree.mkdir(parents=True)
        with tarfile.open(fileobj=io.BytesIO(archive),mode="r:") as tar:
            tar.extractall(tree,filter="data")
        inputs = [HERE/"trial-base.patch", *(PATCHES/(p+".diff") for p in reversed(patches))]
        for patch in inputs:
            subprocess.run(["git","apply","--unidiff-zero","-"],cwd=tree,input=patch.read_bytes(),
                           env={**os.environ,"GIT_CEILING_DIRECTORIES":str(tree.parent)},check=True)
        if build:
            subprocess.run(["make","-s","-j4","metalpuffer"],cwd=tree,check=True)
        else:
            # Source audit works on systems without the Apple build tools.
            (tree/"metalpuffer").touch()
        yield name,{k:v for k,v in compare.stamp(tree).items() if k!="metalpuffer"}


def audit():
    v,_ = design()
    with tempfile.TemporaryDirectory() as d:
        rebuilt = dict(recover(Path(d),["ref",*v],False))
    # The table contains one fingerprint per code tree, derived from the trial manifests.
    # Checking a reconstruction alone says nothing about the speed of a kernel.
    expected = json.loads((HERE/"source_checksums.json").read_text())
    actual = {name:hashlib.sha256(json.dumps(files,sort_keys=True,separators=(",",":")).encode()).hexdigest()
              for name,files in rebuilt.items()}
    insist(expected==actual and len(actual)==88,"source fingerprints")
    print(f"PASS {len(actual)} reconstructed source trees match the saved checksums")
    if not ARCHIVES.is_dir() and "MP_VARIANT_RECORDS" not in os.environ:
        print("Raw trial records omitted. To check them, set MP_VARIANT_RECORDS to the archive directory.")
        return
    checked = set()
    archives = sorted(ARCHIVES.glob("*.jsonl.gz"))
    insist(len(archives)==113,"full trial set required")
    for file in archives:
        plan = next(read(file))
        insist(plan["event"]=="design","missing design",file)
        for name,files in plan["files"].items():
            recorded = {k:v for k,v in files.items() if k!="metalpuffer"}
            insist(rebuilt[name]==recorded,"source mismatch",file.name,name)
            checked.add(name)
    insist(checked==set(rebuilt),"untested source",set(rebuilt)-checked)
    print(f"PASS {len(checked)} source trees matched the on-device trial archives")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build",type=Path,metavar="DIRECTORY",help="build named controls into fresh directories")
    p.add_argument("variants",nargs="*")
    args = p.parse_args()
    if bool(args.build)!=bool(args.variants):
        p.error("--build requires a directory and one or more variant names")
    if args.build:
        for name,_ in recover(args.build.resolve(),args.variants,True):
            print("Built",name)
    else:
        audit()
