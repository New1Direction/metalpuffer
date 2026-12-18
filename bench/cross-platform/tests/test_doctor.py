"""Tests for runner/doctor.py, the CUDA machine's preflight. A fake machine answers every probe, so they run anywhere.

Run from the repository root: python3 bench/cross-platform/tests/test_doctor.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner import doctor  # noqa: E402

GIB = 1 << 30
GOOD_GPU = "NVIDIA GeForce RTX 5090, 12.0, 575.57.08, 32607 MiB"
NVCC_12_8 = "nvcc: NVIDIA (R) Cuda compiler driver\nCuda compilation tools, release 12.8, V12.8.93\n"


class FakeMachine(doctor.Machine):
    """A Linux box with every tool, one idle RTX 5090 and every library linkable, unless a test changes that."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.cuda = root / "cuda"
        (self.cuda / "include").mkdir(parents=True)
        (self.cuda / "lib64").mkdir(parents=True)
        (self.cuda / "include" / "nccl.h").write_text("")
        (self.cuda / "lib64" / "libnccl.so").write_text("")
        super().__init__(system="Linux", machine="x86_64", python=(3, 12), cuda_home=self.cuda,
                         nccl_include_dirs=(self.cuda / "include",), nccl_lib_dirs=(self.cuda / "lib64",),
                         alias_search_dirs=(root / "lib",))
        self.missing_tools: set[str] = set()
        self.unlinkable: set[str] = set()
        self.gpus = [GOOD_GPU]
        self.apps: list[str] = []
        self.nvcc = NVCC_12_8
        self.free = 200 * GIB
        self.python_nccl = False

    def which(self, name: str) -> str | None:
        return None if name in self.missing_tools else f"/usr/bin/{name}"

    def free_bytes(self, path: Path) -> int:
        return self.free

    def run(self, cmd: list[str], env: dict[str, str] | None = None) -> tuple[int, str]:
        if cmd[0] == "nvcc":
            return 0, self.nvcc
        if cmd[0] == "nvidia-smi" and cmd[1].startswith("--query-gpu"):
            return 0, "\n".join(self.gpus) + "\n"
        if cmd[0] == "nvidia-smi":
            return 0, "\n".join(self.apps) + ("\n" if self.apps else "")
        if cmd[0] == "python":
            return (0, "") if self.python_nccl else (1, "No module named 'nvidia'")
        if cmd[0] == "cc":  # a link test: each -lNAME must be linkable, or aliased in LIBRARY_PATH
            alias_dirs = [Path(d) for d in (env or {}).get("LIBRARY_PATH", "").split(os.pathsep) if d]
            for arg in cmd:
                if arg.startswith("-l"):
                    name = arg[2:]
                    if name in self.unlinkable and not any((d / f"lib{name}.so").exists() for d in alias_dirs):
                        return 1, f"/usr/bin/ld: cannot find -l{name}"
            return 0, ""
        raise AssertionError(f"unexpected probe {cmd}")


class DoctorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.m = FakeMachine(self.root)
        self.work = self.root / "work"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def check(self, name: str, allow_other_gpu: bool = False) -> doctor.Check:
        report = doctor.examine(self.m, self.work, allow_other_gpu=allow_other_gpu)
        return next(c for c in report.checks if c.name == name)

    def test_a_ready_machine_passes_every_check(self) -> None:
        report = doctor.examine(self.m, self.work)
        self.assertTrue(report.ok, [c for c in report.checks if not c.ok])
        self.assertEqual(report.library_path, [])

    def test_only_linux_on_x86_64_is_supported(self) -> None:
        self.m.system = "Darwin"
        self.assertFalse(self.check("os").ok)

    def test_python_must_be_at_least_3_10(self) -> None:
        self.m.python = (3, 9)
        self.assertFalse(self.check("python").ok)

    def test_a_missing_tool_is_named_with_the_package_that_provides_it(self) -> None:
        self.m.missing_tools = {"ccache", "clang"}
        got = self.check("tools")
        self.assertFalse(got.ok)
        self.assertIn("ccache", got.detail)
        self.assertIn("apt-get install -y ccache clang", got.fix)

    def test_nvcc_must_be_at_least_12_8_for_the_rtx_5090(self) -> None:
        self.m.nvcc = NVCC_12_8.replace("release 12.8", "release 12.4")
        self.assertFalse(self.check("nvcc").ok)
        self.m.nvcc = "something else"
        self.assertFalse(self.check("nvcc").ok)
        self.m.nvcc = NVCC_12_8.replace("release 12.8", "release 13.0")
        self.assertTrue(self.check("nvcc").ok)

    def test_exactly_one_gpu_is_required(self) -> None:
        self.m.gpus = [GOOD_GPU, GOOD_GPU]
        self.assertFalse(self.check("gpu").ok)
        self.m.gpus = []
        self.assertFalse(self.check("gpu").ok)

    def test_another_gpu_model_needs_an_explicit_flag(self) -> None:
        self.m.gpus = ["NVIDIA H100 80GB HBM3, 9.0, 570.86.15, 81559 MiB"]
        self.assertFalse(self.check("gpu").ok)
        self.assertTrue(self.check("gpu", allow_other_gpu=True).ok)

    def test_the_gpu_must_be_idle(self) -> None:
        self.m.apps = ["1234, python, 2000 MiB"]
        got = self.check("gpu idle")
        self.assertFalse(got.ok)
        self.assertIn("1234", got.detail)

    def test_nccl_is_found_where_build_sh_looks_or_in_python(self) -> None:
        (self.m.cuda / "include" / "nccl.h").unlink()
        self.assertFalse(self.check("nccl").ok)
        self.m.python_nccl = True
        self.assertTrue(self.check("nccl").ok)

    def test_a_library_found_only_under_another_name_gets_an_alias(self) -> None:
        lib = self.root / "lib"
        lib.mkdir()
        (lib / "libomp.so.5").write_text("")
        self.m.unlinkable = {"omp5"}
        report = doctor.examine(self.m, self.work)
        omp = next(c for c in report.checks if c.name == "link -lomp5")
        self.assertTrue(omp.ok, omp.detail)
        self.assertIn("libomp.so.5", omp.detail)
        alias = Path(report.library_path[0]) / "libomp5.so"
        self.assertEqual(alias.resolve(), (lib / "libomp.so.5").resolve())

    def test_a_library_that_cannot_be_found_fails_with_a_fix(self) -> None:
        self.m.unlinkable = {"GL"}
        got = self.check("link -lGL")
        self.assertFalse(got.ok)
        self.assertIn("libgl1-mesa-dev", got.fix)

    def test_install_deps_installs_only_real_packages_for_what_failed(self) -> None:
        self.m.missing_tools = {"ccache", "clang", "nvcc"}
        self.m.unlinkable = {"GL", "nccl"}
        (self.m.cuda / "include" / "nccl.h").unlink()
        report = doctor.examine(self.m, self.work)
        self.assertEqual(doctor.missing_packages(report), ["ccache", "clang", "libgl1-mesa-dev"])

    def test_too_little_disk_fails(self) -> None:
        self.m.free = 10 * GIB
        self.assertFalse(self.check("disk").ok)


if __name__ == "__main__":
    unittest.main()
