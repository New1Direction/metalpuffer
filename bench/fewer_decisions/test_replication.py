"""Exercise the study guards without a trainer or a real ledger."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import locked
import recipe_search
from ledger import Broken, Ledger
import seeds


class StudyTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.ledger = Ledger(self.base/"private")

    def test_launch_reports_its_own_failure(self):
        with patch.object(recipe_search, "HERE", self.base), \
                patch.object(recipe_search.runs, "launch", return_value=dict(ok=False, reason="timeout")), \
                self.assertRaisesRegex(RuntimeError, "arm: timeout"):
            recipe_search.train(self.ledger, "study", "arm", (16, 64), 1, [(1, recipe_search.PUBLISHED)])

    def test_old_seeds_are_reserved_even_in_a_new_clone(self):
        with self.assertRaises(seeds.Taken):
            seeds.claim(self.ledger, 3_760_056_789, 10, "reuse", scan=lambda *_: [])

    def test_home_paths_stay_out_of_the_public_record(self):
        self.ledger.append("launch", dict(command=[str(Path.home()/"private"/"input")]))
        target = self.base/"copy"
        with self.assertRaises(Broken):
            self.ledger.publish(target)
        self.assertFalse(target.exists())

    def test_archived_study_cannot_be_registered_in_a_new_clone(self):
        with self.assertRaisesRegex(SystemExit, "archived"):
            locked.register(self.ledger, 3_760_050_001)
        self.assertEqual(self.ledger.entries(), [])

    def test_only_the_registered_build_starts_once(self):
        first = 42_000_000
        with patch.object(locked, "hashes", return_value={"metalpuffer": "original"}) as hashes:
            with self.assertRaisesRegex(SystemExit, "claim"):
                locked.register(self.ledger, first)
            seeds.claim(self.ledger, first, locked.POLICIES, "test", scan=lambda *_: [])
            with self.assertRaisesRegex(SystemExit, "register"):
                locked.start(self.ledger, first)
            locked.register(self.ledger, first)
            with self.assertRaisesRegex(SystemExit, "already registered"):
                locked.register(self.ledger, first)
            hashes.return_value = {"metalpuffer": "changed"}
            with self.assertRaisesRegex(SystemExit, "changed"):
                locked.start(self.ledger, first)
            hashes.return_value = {"metalpuffer": "original"}
            self.assertEqual(locked.start(self.ledger, first)["kind"], "attempt")
            with self.assertRaisesRegex(SystemExit, "already started"):
                locked.start(self.ledger, first)

    def test_a_completed_comparison_survives_a_new_clone(self):
        first = 42_000_000
        seeds.claim(self.ledger, first, locked.POLICIES, "test", scan=lambda *_: [])
        with patch.object(locked, "HERE", self.base):
            (self.base/"results").mkdir()
            (self.base/"results"/f"{locked.title(first)}.json").write_text("{}")
            with self.assertRaisesRegex(SystemExit, "archived"):
                locked.register(self.ledger, first)

    def test_rehearsal_failure_leaves_other_weights_intact(self):
        name, first, count = locked.REHEARSAL
        other = self.base/"runs"/f"weights-{name}"/"keep"
        other.parent.mkdir(parents=True)
        other.write_text("keep")
        with patch.object(locked, "HERE", self.base), patch.object(locked.machine, "state", return_value={}), \
                patch.object(locked, "train", side_effect=ValueError("fixture")), self.assertRaises(ValueError):
            locked.study(self.ledger, name, first, count)
        self.assertTrue(other.exists())
        self.assertEqual(list(other.parents[1].iterdir()), [other.parent])


if __name__ == "__main__":
    unittest.main()
