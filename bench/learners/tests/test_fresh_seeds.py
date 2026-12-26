"""Seed checks cover both source code and stored records."""
import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fresh_seeds


class SeedScan(unittest.TestCase):
    def scan(self, first, count, content):
        out = io.StringIO()
        with patch.object(sys, "argv", ["fresh_seeds.py", str(first), str(count)]), \
                patch.object(fresh_seeds, "tips", return_value={}), \
                patch.object(fresh_seeds, "contents", return_value=[("case", content)]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit) as done:
            fresh_seeds.main()
        return done.exception.code, out.getvalue()

    def test_both_sides_of_a_decimal_boundary(self):
        code, report = self.scan(999_999, 2, b"999998 999999 1000000 1000001 1999999")
        self.assertEqual(code, 1)
        self.assertIn("2 numbers inside", report)

    def test_formatted_seeds_in_plans_and_code(self):
        for data in (b"1_234_567", b"1,234,567", b"1234567"):
            with self.subTest(content=data):
                self.assertEqual(self.scan(1_234_566, 2, data)[0], 1)
        self.assertEqual(self.scan(1_234_566, 2, b"91234567 12345670")[0], 0)

    def test_range_must_fit_in_unsigned_seed(self):
        for first, count in ((-1, 1), (1, 0), (2**32-1, 2)):
            with self.subTest(first=first, count=count):
                self.assertEqual(self.scan(first, count, b"")[0], 2)


if __name__ == "__main__":
    unittest.main()
