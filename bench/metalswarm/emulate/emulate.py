#!/usr/bin/env python3
"""Check on any Linux machine that a change to the rollout megakernel keeps every bit of a rollout.

  emulate.py TREE [--against TREE] [--rows 8] [--quick]

TREE is a checkout with the change, by default compared with this one. The kernel text comes from each
checkout's own generator (src/jit_megakernel.hpp) and environment (examples/puffer_breakout.metal),
is compiled as C++ over the `metal_stdlib` in this folder, and plays Breakout from the same start.
Every buffer the kernel can write is compared byte by byte.

It proves that both versions do the same operations in the same order. Whether Apple's compiler rounds
them the same way, and whether the change is faster, needs a Mac.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
T = 32
FLAGS = ["-std=c++20", "-O2", "-march=native", "-ffp-contract=off", "-Xclang", "-ffloat16-excess-precision=none", "-w", f"-I{HERE}", f"-DT_STEPS={T}"]


def sh(*args) -> str:
    r = subprocess.run([str(a) for a in args], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{args[0]} failed:\n{(r.stderr or r.stdout)[:4000]}")
    return r.stdout


def generator(tree: Path, layers: int, rows: int, work: Path) -> str:
    """The Metal source this checkout would compile, printed by its own C++ generator."""
    header = (tree / "src/jit_megakernel.hpp").read_text()
    start, end = header.index("namespace jit_detail {"), header.index("inline std::string sha256_hex24(")
    metal = (tree / "src/metal_ctx.hpp").read_text()
    # The plugin loader's preamble, as the string literals it is written in.
    begin = metal.index('std::string preamble = common_src + "\\n"')
    preamble = metal[begin: metal.index("std::string full_src = preamble", begin)]
    call = f"emit_mingru_single_h32_body({rows}u)" if "emit_mingru_single_h32_body(uint32_t rows)" in header else "emit_mingru_single_h32_body()"
    key = hashlib.sha256((header[start:end] + preamble).encode()).hexdigest()[:12]
    source, tool = work / f"dump-{key}-{layers}-{rows}.cpp", work / f"dump-{key}-{layers}-{rows}"
    source.write_text(f"""
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
namespace mp {{
{header[start:end]}
}}
}}
static std::string file(const char* p) {{ std::ifstream f(p); std::stringstream s; s << f.rdbuf(); return s.str(); }}
int main(int, char** v) {{
    using namespace mp::jit_detail;
    const bool obs_f16 = true;
    const std::string common_src = file(v[1]);
    {preamble}
    const std::string base = preamble + file(v[2]);
    std::string wrapper;
    if (!extract_inline_env_step(base, "mp_env_step", &wrapper)) return 1;
    std::cout << base << "\\n" << wrapper << emit_common_jit_preamble(120, {layers}, 3, {T}, false, false, false, false, 1u) << {call};
}}
""")
    sh("clang++", "-std=c++20", "-O0", "-w", source, "-o", tool)
    return sh(tool, tree / "shaders/common.h", tree / "examples/puffer_breakout.metal")


def compiled(text: str, name: str, work: Path) -> Path:
    """The kernel as an object file, in its own namespace."""
    # Threadgroup variables belong to the group and not to the thread that declares them.
    text, n = re.subn(r"^(\s+)threadgroup\s+(\w+)\s+(\w+)\[([^;]*)\];", r'\1\2* \3 = emu::threadgroup_memory<\2>("\3", \4);', text, flags=re.M)
    if not n:
        raise SystemExit("no threadgroup memory found, so the kernel is not what this tool expects")
    path = work / f"{name}.cpp"
    path.write_text(f'#include <metal_stdlib>\n#include "rollout.h"\nnamespace {name} {{\n{text}\n#include "kernel_tail.inc"\n}}\n')
    out = work / f"{name}.o"
    sh("clang++", *FLAGS, "-c", path, "-o", out)
    return out


def compare(old: str, new: str, cases: list[tuple], rows: tuple[int, int], work: Path) -> list[tuple[str, bool]]:
    objects = [compiled(old, "a", work), compiled(new, "b", work)]
    driver = work / "driver"
    sh("clang++", *FLAGS, HERE / "driver.cpp", *objects, "-o", driver)
    running = [(case, subprocess.Popen([driver, *map(str, rows), *map(str, case)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)) for case in cases]
    results = []
    for case, p in running:
        said = p.communicate()[0].strip() or f"stopped by signal {-p.returncode}"
        results.append((f"{case[0]:4} environments, mode {case[3]}, seed {case[4]}: {said}", p.returncode == 0))
    return results


# environments, rollouts, layers, mode, seed. Modes are explained in driver.cpp. 00100 is the frontier recipe's.
CASES = [(512, 12, 1, "00100", 1), (512, 8, 1, "10110", 2), (130, 20, 1, "11000", 3), (37, 40, 1, "01110", 4)]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tree", type=Path)
    p.add_argument("--against", type=Path, default=ROOT)
    p.add_argument("--rows", type=int, default=8, help="environments per threadgroup in TREE")
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    ok = True
    with tempfile.TemporaryDirectory(prefix="emulate-") as temp:
        for layers in (1,) if a.quick else (1, 2):
            work = Path(temp) / str(layers)
            work.mkdir()
            old, new = generator(a.against, layers, 64, work), generator(a.tree, layers, a.rows, work)
            print(f"{layers} layer{'s' * (layers > 1)}, 64 rows against {a.rows}")
            cases = [(c[0], 3 if a.quick else c[1] // layers, layers, *c[3:]) for c in CASES]
            for line, good in compare(old, new, cases, (64, a.rows), work):
                print(f"  {line}")
                ok &= good
    print("PASS every byte agrees" if ok else "FAIL")
    return not ok


if __name__ == "__main__":
    sys.exit(main())
