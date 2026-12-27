"""Negative controls for the offline audit and isolation of the new launcher."""

from __future__ import annotations

import gzip
from pathlib import Path
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import audit
import run
import trial


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = audit.load(audit.DATA)
        cls.files = ZipFile(audit.DATA / "games.zip")
        cls.addClassCleanup(cls.files.close)

    def test_superseded_study_source_is_still_checked(self):
        original = audit.sha
        for name in ("build.sh", "worker.c", "run.py"):
            snapshot = audit.HERE / "history" / (name + ".txt")

            def changed(file):
                return "0" * 64 if file == snapshot else original(file)

            with self.subTest(name=name), patch.object(audit, "sha", side_effect=changed):
                with self.assertRaisesRegex(ValueError, "release source " + name):
                    audit.load(audit.DATA)

    def test_gzip_header_only_change(self):
        name = "confirm/266001/episodes.csv.gz"
        blob = self.files.read(name)
        other = bytearray(blob)
        other[4] ^= 1
        self.assertEqual(gzip.decompress(other), gzip.decompress(blob))
        with self.assertRaisesRegex(ValueError, "episode bytes"):
            audit.episode_stats(other, self.records[name])

    def test_early_clock(self):
        result = self.records["confirm/266001/result.json"]
        with patch.dict(result, launch_to_score_s=result["engine_s"]):
            with self.assertRaisesRegex(ValueError, "clock"):
                audit.launch(self.records, "confirm/266001", 266001, self.files)

    def test_reset_seed(self):
        command = self.records["confirm/266001/command.json"]
        with patch.dict(command, eval_seed=0):
            with self.assertRaisesRegex(ValueError, "command change"):
                audit.training(self.records, "confirm/266001", 266001)

    def test_shorter_score(self):
        info = self.records["t11/corpus/265001.json"]
        with patch.dict(info, episodes=1023):
            with self.assertRaisesRegex(ValueError, "episode statistics"):
                audit.identity(self.records, "t11")

    def test_rejected_change(self):
        for n in (7, 10, 12, 14):
            result = trial.describe(self.records[f"t{n}/paired.json"])
            self.assertFalse(result["keep"])
        self.assertEqual(len(self.records["t13/summary.json"]["failures"]), 41)

    def test_missing_seed(self):
        with patch.dict(
            self.records, {"confirm/time.json": self.records["confirm/time.json"][:-1]}
        ):
            with self.assertRaisesRegex(ValueError, "missing attempts"):
                audit.confirm(self.records, self.files)

    def test_either_crosscheck_can_veto(self):
        retrieve = self.files.read
        for label in ("original", "queue"):

            def changed(name):
                data = retrieve(name)
                return (
                    data + b"!"
                    if name.endswith("/crosscheck/" + label + ".csv.gz")
                    else data
                )

            with patch.object(self.files, "read", side_effect=changed):
                with self.assertRaisesRegex(ValueError, "different confirm"):
                    audit.confirm(self.records, self.files)


class LauncherTests(unittest.TestCase):
    def test_schedule(self):
        used = set(audit.BASELINE) | set(audit.SEEDS) | set(range(265011, 265042))
        for number in range(1, 15):
            jobs = trial.schedule(number)
            self.assertEqual(len(jobs), 20)
            self.assertEqual(sum(first == "a" for s, first in jobs[::2]), 5)
            for (s, first), (p, second) in zip(jobs[::2], jobs[1::2], strict=True):
                self.assertNotIn(s, used)
                used.add(s)
                self.assertEqual(s, p)
                self.assertEqual({first, second}, {"a", "b"})

    def test_restore_on_error(self):
        q = run.queue_eval
        e = run.evaluate
        before = (q.HERE, q.scheduled, e.sharded, e.WORKERS)
        with self.assertRaisesRegex(RuntimeError, "early failure"):
            with run.using(Path(__file__)):
                self.assertEqual(e.WORKERS, 10)
                self.assertIsNot(q.scheduled, before[1])
                raise RuntimeError("early failure")
        self.assertEqual(before, (q.HERE, q.scheduled, e.sharded, e.WORKERS))

    def test_refuse_pre_fix_scorer(self):
        with patch.object(run.subprocess, "Popen") as spawn:
            child = spawn.return_value.__enter__.return_value
            child.communicate.return_value = (b"", None)
            child.returncode = 2  # The old worker accepts only three arguments.
            with self.assertRaisesRegex(ValueError, "Rebuild"):
                run.records(Path("verify"), "uniform", 1, 1024, 32, 1, None)
            self.assertEqual(spawn.call_args.args[0][-1], "--require-frozen")

    def test_refuse_protocol_override_before_spawn(self):
        for args in [(512, 32, 1), (1024, 64, 1), (1024, 32, 2)]:
            with self.assertRaisesRegex(ValueError, "fixed Breakout"):
                run.records(Path(__file__), "uniform", 1, *args, None)


if __name__ == "__main__":
    unittest.main()
