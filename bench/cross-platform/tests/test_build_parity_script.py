"""Tests for cuda/build_parity.sh (BENCHMARK_PLAN.md amendment 8). Stand-ins for nvcc and make record what the
script would compile, so the tests need neither a GPU nor the CUDA toolkit.

Run from the repository root: python3 bench/cross-platform/tests/test_build_parity_script.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

XP = Path(__file__).resolve().parents[1]
SCRIPT = XP / "cuda" / "build_parity.sh"
VENDORED = XP / "reference" / "pufferlib" / "ocean" / "breakout" / "breakout.cu"

# Logs each call's arguments one per line, a blank line after each call, and creates the file named by -o.
FAKE_NVCC = """#!/bin/sh
log="$(dirname "$0")/nvcc.log"
for a in "$@"; do printf '%s\\n' "$a" >> "$log"; done
printf '\\n' >> "$log"
if [ "$1" = "--version" ]; then
    echo "Cuda compilation tools, release 12.8, V12.8.93"; echo "Build cuda_12.8"; exit 0
fi
prev=""
for a in "$@"; do if [ "$prev" = "-o" ]; then : > "$a"; fi; prev="$a"; done
exit 0
"""


class BuildParityScriptTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        tools = tmp / "bin"
        tools.mkdir()
        for name, text in (("nvcc", FAKE_NVCC), ("make", "#!/bin/sh\nexit 0\n")):
            (tools / name).write_text(text)
            (tools / name).chmod(0o755)
        puffer = tmp / "pufferlib"
        (puffer / "ocean" / "breakout").mkdir(parents=True)
        shutil.copy(VENDORED, puffer / "ocean" / "breakout" / "breakout.cu")
        self.out = tmp / "out"
        env = {**os.environ, "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}", "NVCC": str(tools / "nvcc"),
               "NVCC_ARCH": "sm_120"}
        done = subprocess.run(["bash", str(SCRIPT), str(puffer), str(self.out)], env=env, capture_output=True,
                              text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        log = (tools / "nvcc.log").read_text().strip("\n")
        self.calls = [call.split("\n") for call in log.split("\n\n")]

    def call_building(self, binary: str) -> list[str]:
        calls = [c for c in self.calls if "-o" in c and Path(c[c.index("-o") + 1]).name == binary]
        self.assertEqual(len(calls), 1, binary)
        return calls[0]

    def test_the_unfused_harness_turns_fusion_off_and_links_the_strict_reference(self) -> None:
        call = self.call_building("breakout_parity_cuda_unfused")
        self.assertIn("-fmad=false", call)
        self.assertIn('-DREF_MODE="strict"', call)
        self.assertIn("-arch=sm_120", call)
        self.assertTrue(any(a.endswith("/build/breakout_ref_strict.o") for a in call))

    def test_the_fused_harnesses_keep_nvccs_default_fusion(self) -> None:
        for binary, reference in (("breakout_parity_cuda_fma", "fma"), ("breakout_parity_cuda_strict", "strict")):
            with self.subTest(binary=binary):
                call = self.call_building(binary)
                self.assertNotIn("-fmad=false", call)
                self.assertTrue(any(a.endswith(f"/build/breakout_ref_{reference}.o") for a in call))

    def test_the_build_record_names_the_unfused_build(self) -> None:
        info = (self.out / "build_info_cuda.txt").read_text()
        self.assertIn("unfused: -fmad=false", info)


if __name__ == "__main__":
    unittest.main()
