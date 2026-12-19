"""Tests for runner/sums.py: sealing a session with SHA256SUMS, checking the seal, and extending it with an
evaluation's outputs only after every file it already lists has been checked. And the file times the seal records in
MTIMES, checked after a copy.

Run from the repository root: python3 bench/cross-platform/tests/test_sums.py
"""

from __future__ import annotations

import json
import os
import sys
import tarfile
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


SECOND_NS = 1_000_000_000
NO_TIMES_NOTE = "MTIMES: none, so file times cannot be checked (sealed before BENCHMARK_PLAN.md amendment 11)"


def set_time_ns(path: Path, mtime_ns: int) -> None:
    os.utime(path, ns=(mtime_ns, mtime_ns))


class TimesTest(unittest.TestCase):
    """Plan amendment 11: the seal records every file's modification time in MTIMES, beside its checksum, so that a
    copy which changes the times is seen. A session's checkpoint times were lost to one that truncated them."""

    BASE_NS = 1_766_012_345 * SECOND_NS
    NAMES = ("run/ck.1", "run/ck.2", "run/ck.3", "run/ck.4", "run/train.jsonl")

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "session"
        (self.root / "run").mkdir(parents=True)
        self.written = {name: self.BASE_NS + k * SECOND_NS + 678_901_234 for k, name in enumerate(self.NAMES)}
        for name, ns in self.written.items():
            (self.root / name).write_text(name)
            set_time_ns(self.root / name, ns)
        sums.write_sums(self.root)

    def truncate(self, names: tuple[str, ...]) -> None:
        """What the Mac's rsync did: each file time loses its sub-second part."""
        for name in names:
            set_time_ns(self.root / name, self.written[name] - self.written[name] % SECOND_NS)

    def seal_as_before_the_amendment(self) -> None:
        (self.root / "MTIMES").unlink()
        listed = (self.root / "SHA256SUMS").read_text().splitlines()
        (self.root / "SHA256SUMS").write_text("\n".join(x for x in listed if not x.endswith("  MTIMES")) + "\n")

    def test_the_seal_records_every_file_s_time_in_the_order_of_its_checksums(self) -> None:
        self.assertEqual((self.root / "MTIMES").read_text().splitlines(),
                         [f"{ns}  {name}" for name, ns in self.written.items()])
        self.assertEqual(sums.read_times(self.root), self.written)
        self.assertEqual([name for name in sums.read_sums(self.root) if name != "MTIMES"], list(self.written))

    def test_the_times_are_sealed_like_any_other_file(self) -> None:
        self.assertIn("MTIMES", sums.read_sums(self.root))
        self.assertEqual(sums.check_sums(self.root), [])
        (self.root / "MTIMES").write_text(f"{self.BASE_NS}  run/ck.1\n")
        self.assertEqual(sums.check_sums(self.root), ["MTIMES: changed"])

    def test_untouched_files_match_their_recorded_times(self) -> None:
        self.assertEqual(sums.check_times(self.root), [])

    def test_a_seal_without_recorded_times_has_none_to_read_or_check(self) -> None:
        self.seal_as_before_the_amendment()
        self.truncate(self.NAMES)
        self.assertIsNone(sums.read_times(self.root))
        self.assertEqual(sums.check_times(self.root), [])

    def test_times_a_copy_truncated_are_one_line_that_names_the_first_three_files(self) -> None:
        self.truncate(self.NAMES[:4])
        self.assertEqual(sums.check_times(self.root),
                         ["4 of 5 file times lost their sub-second part: a copy truncated them "
                          "(first: run/ck.1, run/ck.2, run/ck.3)"])

    def test_any_other_difference_is_a_second_line(self) -> None:
        self.truncate(self.NAMES[:1])
        set_time_ns(self.root / "run/ck.2", self.written["run/ck.2"] + 5 * SECOND_NS)
        set_time_ns(self.root / "run/ck.3", self.written["run/ck.3"] - self.written["run/ck.3"] % SECOND_NS - SECOND_NS)
        self.assertEqual(sums.check_times(self.root),
                         ["1 of 5 file times lost their sub-second part: a copy truncated them (first: run/ck.1)",
                          "2 of 5 file times differ from MTIMES (first: run/ck.2, run/ck.3)"])

    def test_a_time_within_the_tolerance_matches_and_one_nanosecond_past_it_differs(self) -> None:
        path, written = self.root / "run/ck.1", self.written["run/ck.1"]
        for near in (written + sums.TIME_TOLERANCE_NS, written - sums.TIME_TOLERANCE_NS):
            set_time_ns(path, near)
            self.assertEqual(sums.check_times(self.root), [])
        set_time_ns(path, written + sums.TIME_TOLERANCE_NS + 1)
        self.assertEqual(sums.check_times(self.root), ["1 of 5 file times differ from MTIMES (first: run/ck.1)"])

    def test_a_recorded_whole_second_that_moved_is_a_difference_not_a_truncation(self) -> None:
        self.truncate(self.NAMES[:1])
        sums.write_sums(self.root)  # sealed with a whole-second time: it has no sub-second part to lose
        set_time_ns(self.root / "run/ck.1", self.written["run/ck.1"] - self.written["run/ck.1"] % SECOND_NS - SECOND_NS)
        self.assertEqual(sums.check_times(self.root), ["1 of 5 file times differ from MTIMES (first: run/ck.1)"])

    def test_recorded_times_that_cannot_be_read_are_reported_not_raised(self) -> None:
        (self.root / "MTIMES").write_text("yesterday  run/ck.1\n")
        self.assertEqual(sums.check_times(self.root),
                         ["MTIMES: a line that is not '<st_mtime_ns>  <relative path>': 'yesterday  run/ck.1'"])
        self.assertEqual(sums.check_sums(self.root), ["MTIMES: changed"])

    def test_a_copy_through_a_python_tar_archive_keeps_every_time_within_the_tolerance(self) -> None:
        archive, copied = Path(self.tmp.name) / "session.tar.gz", Path(self.tmp.name) / "copied"
        with tarfile.open(archive, "w:gz") as tar:  # as run_cuda.py's archive stage writes the records
            tar.add(self.root, arcname="session")
        with tarfile.open(archive) as tar:
            tar.extractall(copied)
        self.assertEqual(sums.check_sums(copied / "session"), [])
        self.assertEqual(sums.check_times(copied / "session"), [])

    def test_the_session_record_and_missing_files_are_left_to_the_checksums(self) -> None:
        (self.root / "session.json").write_text("{}")
        set_time_ns(self.root / "session.json", self.BASE_NS + 123)
        sums.write_sums(self.root)
        self.assertIn("session.json", sums.read_times(self.root))
        set_time_ns(self.root / "session.json", self.BASE_NS + 60 * SECOND_NS)  # rewritten by the archive stage
        (self.root / "run/ck.4").unlink()
        self.assertEqual(sums.check_times(self.root), [])
        self.assertEqual(sums.check_sums(self.root), ["run/ck.4: missing"])
        self.truncate(self.NAMES[:1])
        self.assertEqual(sums.check_times(self.root),  # of the 4 files that are left, without session.json
                         ["1 of 4 file times lost their sub-second part: a copy truncated them (first: run/ck.1)"])

    def test_resealing_a_copy_keeps_every_recorded_time_and_adds_only_the_new_files(self) -> None:
        self.truncate(self.NAMES)
        (self.root / "run/evals.json").write_text("{}")
        set_time_ns(self.root / "run/evals.json", self.BASE_NS + 3_600 * SECOND_NS + 5)

        sums.reseal(self.root)

        self.assertEqual(sums.read_times(self.root),
                         {**self.written, "run/evals.json": self.BASE_NS + 3_600 * SECOND_NS + 5})
        self.assertEqual(list(sums.read_times(self.root)), [n for n in sums.read_sums(self.root) if n != "MTIMES"])
        self.assertEqual(sums.check_sums(self.root), [])
        self.assertEqual(sums.check_times(self.root),  # the copy's truncation is still seen after the reseal
                         ["5 of 6 file times lost their sub-second part: a copy truncated them "
                          "(first: run/ck.1, run/ck.2, run/ck.3)"])

    def test_resealing_a_seal_without_recorded_times_does_not_invent_them(self) -> None:
        self.seal_as_before_the_amendment()
        (self.root / "run/evals.json").write_text("{}")

        sums.reseal(self.root)

        self.assertFalse((self.root / "MTIMES").exists())
        self.assertEqual(sums.check_sums(self.root), [])
        self.assertIn("run/evals.json", sums.read_sums(self.root))

    def test_a_seal_with_recorded_times_has_no_note(self) -> None:
        self.assertEqual(sums.seal_notes(self.root), [])

    def test_a_seal_from_before_the_amendment_notes_that_its_times_cannot_be_checked(self) -> None:
        self.seal_as_before_the_amendment()
        self.assertEqual(sums.check_sums(self.root), [])
        self.assertEqual(sums.seal_notes(self.root), [NO_TIMES_NOTE])

    def test_an_unsealed_directory_has_no_note(self) -> None:
        (self.root / "MTIMES").unlink()
        (self.root / "SHA256SUMS").unlink()
        self.assertEqual(sums.seal_notes(self.root), [])


if __name__ == "__main__":
    unittest.main()
