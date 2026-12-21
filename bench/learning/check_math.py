"""Compare every positive float in [2^-13,2) and its negative with host libm."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
H2H = HERE.parent / "head_to_head"
sys.path.insert(0, str(H2H))
from common import STOCK, require, sha
from overlay import replace


def audit():
    src = STOCK.read_text()
    trig = src[src.index("static inline float2 pb_sum") : src.index("// Metal flushes")]
    probe = (H2H / "native/libm_table.mm").read_text()
    probe = replace(probe, "kernel void trig(", trig + "\nkernel void trig(")
    probe = replace(probe, "bits(4.0f)", "bits(2.0f)")
    probe = replace(probe, "float2(precise::sin(x), precise::cos(x))", "pb_sincos(x)")
    # A separate sign pass catches any symmetry problem. No generated data is
    # loaded by the trainer. Reuse the old signed-ULP histogram on /dev/null.
    combined = {"plugin": sha(STOCK), "checks": []}
    with tempfile.TemporaryDirectory() as d:
        unit, exe = Path(d) / "probe.mm", Path(d) / "probe"
        for sign in (1, -1):
            s = probe
            if sign < 0:
                s = replace(s, "x = as_type<float>(start + i)", "x = -as_type<float>(start + i)")
                s = replace(s, "x = value(start+i)", "x = -value(start+i)")
            unit.write_text(s)
            subprocess.run(
                [
                    "clang++",
                    "-O2",
                    "-fno-builtin",
                    "-fobjc-arc",
                    "-std=c++20",
                    unit,
                    "-framework",
                    "Foundation",
                    "-framework",
                    "Metal",
                    "-o",
                    exe,
                ],
                check=True,
            )
            stats = json.loads(subprocess.check_output([exe, "/dev/null"]))
            combined["checks"].append(dict(stats, sign=sign))
    print(json.dumps(combined, sort_keys=True, indent=2))
    for row in combined["checks"]:
        for fn in ("sin", "cos"):
            require(
                row[f"{fn}_ulp_corrections"]["0"] == row["inputs"] == 14 << 23,
                f"nonidentical {fn}f rounding",
            )
            bits = row[f"launch_{fn}_bits"]
            require(f"as_type<float>({bits}u) * speed_tick" in src, "different launch constant")


if __name__ == "__main__":
    audit()
