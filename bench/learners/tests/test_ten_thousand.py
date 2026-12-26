"""Fast checks for the 10,000-policy verifier. No GPU or pretrained weights required."""
import contextlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ten_thousand as study


class Verification(unittest.TestCase):
    def args(self, *args):
        with patch.object(sys, "argv", ["ten_thousand.py", *args]):
            return study.arguments()

    def test_only_fixed_protocol_is_official(self):
        self.assertTrue(self.args().official)
        for flags in (["--launches", "4"], ["--skip-farama"], ["--steps", "1234"]):
            with self.subTest(flags=flags):
                self.assertFalse(self.args(*flags).official)

    def test_seed_block_does_not_wrap(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for first in ("-1", str(2**32-29_999)):
                with self.subTest(first=first), self.assertRaises(SystemExit):
                    self.args("--seed", first)
            self.assertEqual(self.args("--seed", str(2**32-30_000)).seed, 2**32-30_000)

    def test_bad_launch_and_unconfirmed_replay_count(self):
        cfg = SimpleNamespace(learners=10_000)
        rows = [dict(launch=1, ok=True, at_strict_gate=9_900)]
        self.assertEqual(study.verdict(cfg, rows, {"confirmed": 10_000}), [])
        self.assertTrue(study.verdict(cfg, rows, None))
        rows.append(dict(launch=2, ok=False, error="stopped"))
        rows.append(dict(launch=3, ok=True, at_strict_gate=9_899))
        self.assertEqual(len(study.verdict(cfg, rows, {"confirmed": 9_999})), 3)

    def test_partial_game_stream_fails(self):
        cfg = SimpleNamespace(task="fourrooms")
        predictions = [dict(seed=39, games="fake")]
        for count in (study.GAMES-1, study.GAMES+1):
            with self.subTest(count=count), patch.object(study, "recipe", return_value=[]), \
                    patch.object(study.subprocess, "Popen") as player:
                child = player.return_value.__enter__.return_value
                child.stdout = [json.dumps(dict(type="game"))]*count
                child.returncode = 0
                with self.assertRaisesRegex(RuntimeError, "incomplete"):
                    list(study.recorded_games(cfg, Path("."), predictions))


if __name__ == "__main__":
    unittest.main()
