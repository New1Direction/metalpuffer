"""Write reviewable diffs of the actual generated training sources."""

from __future__ import annotations

import argparse
import difflib
from pathlib import Path
from common import HERE, BUILD, ROOT, RAW, read, require, sha


def compare(base, target, title):
    original = base.read_text().splitlines()
    actual = target.read_text().splitlines()
    section = [
        f"## {title}",
        "",
        f"Input SHA-256 `{sha(base)}`",
        "",
        f"Build input SHA-256 `{sha(target)}`",
        "",
    ]
    if original == actual:
        return section + ["The generated file is byte-identical.", ""]
    patch = difflib.unified_diff(
        original,
        actual,
        "pinned/" + base.name,
        target.relative_to(HERE).as_posix(),
        lineterm="",
        n=2,
    )
    return section + ["```diff", *(line.rstrip() for line in patch), "```", ""]


def generate(upstream):
    artifacts = read(RAW / "metal/smoke/plan.json")["artifacts"]
    output = [
        "# Generated source differences",
        "",
        "These diffs compare the pinned sources with the training inputs.",
        "The CUDA diff shows code generation only. It is not evidence of compilation",
        "or device execution. Whitespace at the ends of displayed lines is omitted.",
        "The SHA-256 values cover the original bytes. See [the branch pins](manifests/sources.json),",
        "[shared clock](native/boundary.hpp), [worker fence](native/lag.hpp) and",
        "[math loader](native/table.hpp). No diagnostic-only executable supplies a training time.",
        "",
    ]
    for orig, tgt, title in [
        (
            "examples/puffer_breakout.metal",
            "reference_breakout.metal",
            "Environment, both Metal modes",
        ),
        ("src/main.mm", "native/main.mm", "Process entry, both Metal modes"),
        ("src/cpu_mingru.mm", "cpu_mingru.mm", "Worker completion, both Metal modes"),
        ("src/ppo.mm", "native/ppo.mm", "Clock and math library, native Metal"),
        (
            "src/ppo.mm",
            "matched/ppo.mm",
            "Clock, math library and matched FP32 optimizer",
        ),
        (
            "shaders/opt.metal",
            "matched/shaders/opt.metal",
            "Bias updates in the matched build",
        ),
        (
            "shaders/puffernet.metal",
            "matched/shaders/puffernet.metal",
            "Matched encoder, recurrence and gradients",
        ),
        ("shaders/puffernet.metal", "native/shaders/puffernet.metal", "Native network"),
    ]:
        test = BUILD / tgt
        key = test.relative_to(ROOT).as_posix()
        if key in artifacts:
            require(sha(test) == artifacts[key], "different Metal input " + key)
        output += compare(ROOT / orig, test, title)
    require(
        sha(BUILD / "matched/main.mm") == sha(BUILD / "native/main.mm"),
        "different entry",
    )
    require(
        sha(BUILD / "native/shaders/opt.metal") == sha(ROOT / "shaders/opt.metal"),
        "changed native optimizer",
    )
    cuda = BUILD / "cuda/src/pufferl.cu"
    require(
        sha(cuda) == read(BUILD / "cuda_sources.json")["puffer"]["sha256"],
        "CUDA build source",
    )
    require(
        sha(upstream / "src/pufferl.cu")
        == read(BUILD / "cuda_sources.json")["stock"]["sha256"],
        "different upstream source",
    )
    output += compare(
        upstream / "src/pufferl.cu", cuda, "CUDA training observer, both precisions"
    )
    return "\n".join(output).rstrip() + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pufferlib", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = generate(args.pufferlib)
    target = HERE / "SOURCE_DIFFS.md"
    if args.check:
        require(target.read_text() == report, "generated training sources differ")
        print("PASS generated source diffs")
    else:
        target.write_text(report)
