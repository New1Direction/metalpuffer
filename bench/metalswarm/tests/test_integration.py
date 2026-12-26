"""The offline check must preserve the lab's append-only history."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check  # noqa: E402


class JournalCopy(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        here = self.root / "bench/metalswarm"
        self.file = here / "lab/state/journal.jsonl"
        self.file.parent.mkdir(parents=True)
        self.enterContext(patch.multiple(check, ROOT=self.root, HERE=here))
        self.committed = b'{"n":1}\n{"n":2}\n'
        self.show = self.enterContext(patch.object(check.subprocess, "check_output", return_value=self.committed))

    def test_accepts_original_and_appended_events(self):
        for data in (self.committed, self.committed + b'{"n":3}\n'):
            with self.subTest(data=data):
                self.file.write_bytes(data)
                self.assertEqual(check.journal_bytes(), data)
                self.show.assert_called_with(
                    ["git", "show", "HEAD:bench/metalswarm/lab/state/journal.jsonl"], cwd=self.root
                )

    def test_refuses_lost_changed_or_incomplete_events_without_repair(self):
        for data in (b'{"n":1}\n', b'{"n":1}\n{"n":9}\n', self.committed + b'{"n":'):
            with self.subTest(data=data):
                self.file.write_bytes(data)
                with self.assertRaises(ValueError):
                    check.journal_bytes()
                self.assertEqual(self.file.read_bytes(), data)
