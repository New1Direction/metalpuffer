"""Tests for runner/logs.py, the reader for MetalPuffer's per-iteration JSONL log.

Run from the repository root: python3 bench/cross-platform/tests/test_logs.py
"""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner import logs  # noqa: E402

DIVERGED = ('{"iter":2,"steps":524288,"pg_loss":0.01767,"vf_loss":nan,"entropy":-nan,"kl":inf,"grad_norm":-inf,'
            '"lr":0.0217}\n')


class ReadJsonlTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "train.jsonl"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def read(self, text: str) -> logs.JsonlLog:
        self.path.write_text(text)
        return logs.read_jsonl(self.path)

    def test_non_finite_values_written_by_printf_are_read_as_floats(self) -> None:
        rec = self.read('{"iter":1,"steps":262144,"vf_loss":1.5}\n' + DIVERGED).records[-1]
        self.assertEqual(rec["steps"], 524288)
        self.assertTrue(math.isnan(rec["vf_loss"]) and math.isnan(rec["entropy"]))
        self.assertEqual((rec["kl"], rec["grad_norm"]), (math.inf, -math.inf))
        self.assertEqual(rec["lr"], 0.0217)

    def test_upper_case_tokens_are_read_too(self) -> None:
        rec = self.read('{"a":NAN,"b":-INF,"c":Infinity,"d":NaN}\n').records[0]
        self.assertTrue(math.isnan(rec["a"]) and math.isnan(rec["d"]))
        self.assertEqual((rec["b"], rec["c"]), (-math.inf, math.inf))

    def test_text_that_only_contains_nan_or_inf_is_left_alone(self) -> None:
        rec = self.read('{"nan":1,"info":"inf","note":"a:nan,b [inf]","esc":"q\\":nan,","x":0.5}\n').records[0]
        self.assertEqual(rec, {"nan": 1, "info": "inf", "note": "a:nan,b [inf]", "esc": 'q":nan,', "x": 0.5})

    def test_a_last_line_cut_off_by_a_kill_is_dropped_and_reported(self) -> None:
        log = self.read('{"iter":1,"steps":65536}\n{"iter":2,"steps":131072}\n{"iter":3,"ste')
        self.assertEqual([r["iter"] for r in log.records], [1, 2])
        self.assertTrue(log.partial_last_line)

    def test_a_complete_log_has_no_partial_line(self) -> None:
        log = self.read('{"iter":1,"steps":65536}\n')
        self.assertFalse(log.partial_last_line)

    def test_a_complete_last_line_without_a_newline_is_kept(self) -> None:
        log = self.read('{"iter":1,"steps":65536}\n{"iter":2,"steps":131072}')
        self.assertEqual([r["iter"] for r in log.records], [1, 2])
        self.assertFalse(log.partial_last_line)

    def test_a_malformed_line_before_the_end_is_an_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            self.read('{"iter":1}\n{"iter":2,,}\n{"iter":3}\n')

    def test_a_malformed_last_line_that_ends_in_a_newline_is_an_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            self.read('{"iter":1}\n{"iter":2,\n')

    def test_blank_lines_are_skipped_and_an_empty_log_has_no_records(self) -> None:
        self.assertEqual(len(self.read('{"iter":1}\n\n{"iter":2}\n').records), 2)
        self.assertEqual(self.read("").records, ())

    def test_a_line_that_is_not_an_object_is_an_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1"):
            self.read("[1, 2]\n")


if __name__ == "__main__":
    unittest.main()
