"""Run the frozen gate on the promoted plugin, keeping source identities explicit."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
H2H = HERE.parent / "head_to_head"
sys.path.insert(0, str(H2H))
import parity
from common import ROOT, STOCK, XP, read, require, sha

BASE = "77bf9b61142ba41c947d04859e01f04006e5091d"


ARCHIVE_READERS = ("evidence.py", "legacy_eval.py", "review.py")


def check_inputs(backend):
    require(backend == "metal", "M4 study only")
    # The new trainer and plugin are the subjects under test. The observer,
    # upstream, action tapes, CPU environment and acceptance criteria remain pinned.
    # Only the historical archive readers now point at the original plugin
    # snapshot. Training, evaluation, input generation and replay are frozen.
    snapshot = H2H / "historical/stock.metal"
    require(
        sha(snapshot) == read(H2H / "manifests/environment.json")["sha256"]["stock_metal"],
        "historical plugin changed",
    )
    # The new historical reader must also carry a valid inventory, and
    # every historical result and protocol hash must still equal its old value.
    import seal

    seal.verify()
    previous = subprocess.check_output(
        ["git", "show", BASE + ":bench/head_to_head/manifests/study.sha256"],
        cwd=ROOT,
        text=True,
    )

    def rows(source):
        return {row[66:]: row[:64] for row in source.splitlines()}

    old, current = rows(previous), rows(seal.SEAL.read_text())
    require(set(current) == set(old) | {"historical/stock.metal"}, "historical inventory changed")
    require(
        all(current[k] == v for k, v in old.items() if k not in ARCHIVE_READERS),
        "archived inputs or results changed",
    )
    subprocess.run(
        [
            "git",
            "diff",
            "--exit-code",
            BASE,
            "--",
            "bench/head_to_head",
            "bench/cross-platform/reference",
            "bench/cross-platform/eval",
            "bench/cross-platform/parity/parity_core.hpp",
            *(":(exclude)bench/head_to_head/" + key for key in ARCHIVE_READERS),
            ":(exclude)bench/head_to_head/historical/stock.metal",
            ":(exclude)bench/head_to_head/manifests/study.sha256",
        ],
        cwd=ROOT,
        check=True,
    )
    sys.path.insert(0, str(XP))
    from runner import upstream

    require(not upstream.verify_checkout(XP / "reference/pufferlib"), "upstream source changed")


def run(out):
    out.mkdir(exist_ok=False, parents=True)
    parity.source_check = check_inputs
    parity.BUILD = HERE / "build/gate"
    for name, obs in (("plugin", "fp16"), ("inline", "fp16"), ("fp32", "fp32")):
        if name == "inline":
            os.environ["H2H_CHECK_INLINE"] = "1"
        else:
            os.environ.pop("H2H_CHECK_INLINE", None)
        dest = out / (name + ".json")
        require(parity.replay("metal", STOCK, dest, obs) == 0, "gate failed " + name)
    for name in ("plugin", "inline", "fp32"):
        d = read(out / (name + ".json"))
        require(d["plugin"] == sha(STOCK) and parity.validate(d), "gate failed " + name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
