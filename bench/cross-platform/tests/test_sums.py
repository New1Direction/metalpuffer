"""Tests for runner/sums.py: sealing a session with SHA256SUMS, checking the seal, and extending it with an
evaluation's outputs only after every file it already lists has been checked.

Run from the repository root: python3 bench/cross-platform/tests/test_sums.py
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner import sums  # noqa: E402


class ResealTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "run").mkdir()
        (self.root / "run" / "train.jsonl").write_text("{}\n")
        sums.write_sums(self.root)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_new_files_join_the_seal_once_every_listed_file_checks(self) -> None:
        (self.root / "run" / "evals.json").write_text("{}")
        self.assertEqual(sums.check_sums(self.root), ["run/evals.json: not in SHA256SUMS"])
        sums.reseal(self.root)
        self.assertEqual(sums.check_sums(self.root), [])
        self.assertIn("run/evals.json", sums.read_sums(self.root))

    def test_a_changed_listed_file_blocks_the_reseal_and_keeps_the_old_seal(self) -> None:
        before = (self.root / "SHA256SUMS").read_text()
        (self.root / "run" / "train.jsonl").write_text("edited\n")
        (self.root / "run" / "evals.json").write_text("{}")
        with self.assertRaisesRegex(SystemExit, "run/train.jsonl: changed"):
            sums.reseal(self.root)
        self.assertEqual((self.root / "SHA256SUMS").read_text(), before)

    def test_an_unsealed_directory_is_left_unsealed(self) -> None:
        (self.root / "SHA256SUMS").unlink()
        sums.reseal(self.root)
        self.assertFalse((self.root / "SHA256SUMS").exists())


if __name__ == "__main__":
    unittest.main()
