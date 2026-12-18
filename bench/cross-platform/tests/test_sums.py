"""Tests for runner/sums.py: sealing a session with SHA256SUMS, checking the seal, and extending it with an
evaluation's outputs only after every file it already lists has been checked.

Run from the repository root: python3 bench/cross-platform/tests/test_sums.py
"""

from __future__ import annotations

import json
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


class ArchiveRecordTest(unittest.TestCase):
    """The CUDA runner seals a session inside its archive stage and records that stage in session.json afterwards."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.state = {"engine": "pufferlib", "stages": {"doctor": {"finished_utc": "2026-12-17T21:23:22Z"}}}
        (self.root / "session.json").write_text(json.dumps(self.state, indent=1))
        sums.write_sums(self.root)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _record(self, state: dict) -> None:
        (self.root / "session.json").write_text(json.dumps(state, indent=1))

    def _with_archive(self) -> dict:
        archive = {"finished_utc": "2026-12-18T01:06:45Z", "records": "s-records.tar.gz", "sha256": "9ac4"}
        return {**self.state, "stages": {**self.state["stages"], "archive": archive}}

    def test_a_session_record_that_gained_only_the_archive_stage_matches_the_seal(self) -> None:
        self._record(self._with_archive())

        self.assertEqual(sums.check_sums(self.root), [])
        self.assertEqual(sums.seal_notes(self.root),
                         ["session.json: differs from the seal only by the archive stage's record, which the runner "
                          "writes after sealing"])

    def test_any_other_change_to_the_session_record_is_reported(self) -> None:
        self._record({**self._with_archive(), "engine": "edited"})

        self.assertEqual(sums.check_sums(self.root), ["session.json: changed"])
        self.assertEqual(sums.seal_notes(self.root), [])

    def test_a_session_record_that_matches_the_seal_has_no_note(self) -> None:
        self.assertEqual(sums.check_sums(self.root), [])
        self.assertEqual(sums.seal_notes(self.root), [])

    def test_the_seal_is_extended_past_the_archive_record(self) -> None:
        self._record(self._with_archive())
        (self.root / "evals.json").write_text("{}")

        sums.reseal(self.root)

        self.assertEqual(sums.check_sums(self.root), [])
        self.assertEqual(sums.seal_notes(self.root), [])
        self.assertIn("evals.json", sums.read_sums(self.root))


if __name__ == "__main__":
    unittest.main()
