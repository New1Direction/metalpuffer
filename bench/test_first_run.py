#!/usr/bin/env python3
"""Check that --init-env creates new plugins and preserves existing files.

Run from the repo root after `make`:  python3 -m unittest bench/test_first_run.py -v
"""
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BIN = REPO / "metalpuffer"


def metalpuffer(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(BIN), *args], cwd=REPO, capture_output=True, text=True, timeout=120, check=False)


class InitEnvTests(unittest.TestCase):
    def test_init_env_keeps_a_file_that_is_already_there(self) -> None:
        for name, flags in (("my_sim.metal", ()), ("my_sim.c", ("--c11",))):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                file = Path(tmp) / name
                file.write_text("// an afternoon of work\n")
                run = metalpuffer("--init-env", str(file.with_suffix("")), *flags)
                self.assertEqual(file.read_text(), "// an afternoon of work\n")
                self.assertNotEqual(run.returncode, 0)
                self.assertIn(f"'{file}' already exists", run.stderr)

    def test_init_env_refuses_symlinks_even_with_an_explicit_extension(self) -> None:
        for name, flags in (("linked.metal", ()), ("linked.c", ("--c11",))):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                link = Path(tmp) / name
                target = Path(tmp) / "original"
                link.symlink_to(target)
                for exists in (False, True):
                    if exists:
                        target.write_text("keep me")
                    run = metalpuffer("--init-env", str(link), *flags)
                    self.assertNotEqual(run.returncode, 0)
                    self.assertTrue(link.is_symlink())
                    self.assertEqual(target.exists(), exists)
                    if exists:
                        self.assertEqual(target.read_text(), "keep me")

    def test_init_env_reports_a_missing_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "missing" / "new.metal"
            run = metalpuffer("--init-env", str(target))
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("cannot create", run.stderr)
            self.assertNotIn("already exists", run.stderr)
            self.assertFalse(target.exists())

    def test_init_env_writes_a_new_file(self) -> None:
        for name, flags in (("my_sim.metal", ()), ("my_sim.c", ("--c11",))):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                file = Path(tmp) / name
                run = metalpuffer("--init-env", str(file.with_suffix("")), *flags)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn("my_sim", file.read_text())


if __name__ == "__main__":
    unittest.main()
